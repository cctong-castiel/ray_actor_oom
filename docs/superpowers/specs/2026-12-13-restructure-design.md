# Restructure Ray Tune experiments

## Goal

Turn the two root scripts into an importable package. Shared device placement, checkpointing, the epoch loop, and the ASHA Tuner launch live in one class, `RayTuneTrainer`. CIFAR-10 and the heart-disease model stay runnable experiments with their own models, data, and search spaces.

## Folder structure

```text
.
├── .gitignore
├── README.md
├── pyproject.toml
├── docs/
│   └── superpowers/
│       └── specs/
│           └── 2026-12-13-restructure-design.md
├── src/
│   └── ray_actor_oom/
│       ├── __init__.py
│       ├── trainer.py
│       ├── cifar.py
│       └── heart.py
└── tests/
    └── test_trainer.py
```

`ray_pytorch.py` and `ray_kedro_pytorch_eg.py` are removed after their behavior moves into the package.

`pyproject.toml` names the project `ray-actor-oom` at version `0.1.0`. The build backend is setuptools, and package discovery is limited to `src`. Runtime dependencies, unpinned, are the libraries the scripts already import: `filelock`, `numpy`, `pandas`, `ray[tune]`, `scikit-learn`, `torch`, and `torchvision`, plus `pydantic` because current Ray Tune fails to import without it. Requires Python `>=3.9`.

`src/ray_actor_oom/__init__.py` exports `RayTuneTrainer` only.

## RayTuneTrainer

`trainer.py` defines `RayTuneTrainer`. A trial constructs one instance with a checkpoint directory name (`my_model` or `ray_kedro_model`).

### place_model

`place_model(model)` returns `(model, device)`.

- When CUDA is available, `device` is `torch.device("cuda:0")`. When more than one CUDA device is present, the model is wrapped in `nn.DataParallel` before `model.to(device)`.
- Otherwise `device` is `torch.device("cpu")` and the model is not wrapped.
- The criterion is left where it is constructed. `CrossEntropyLoss` has no parameters, and batches are moved onto `device` before the forward pass.

### Checkpoints

`write_checkpoint(model, optimizer)` creates `checkpoint_dir` if needed and saves `(model.state_dict(), optimizer.state_dict())` to `checkpoint_dir/checkpoint.pt`.

`read_checkpoint(path)` is a static method. It calls `torch.load(path)` with no `map_location` and no `weights_only`, then returns the `(model_state, optimizer_state)` tuple.

`load_checkpoint(model, optimizer)` calls `ray.tune.get_checkpoint()`. When a checkpoint exists, it reads `checkpoint.pt` from that directory and loads both state dicts. When none exists, it returns without changing the model or optimizer. Load and save both use the module returned by `place_model`, including a `DataParallel` wrapper when one was applied.

`report(model, optimizer, metrics, report_fn=None)` writes the checkpoint, builds `ray.tune.Checkpoint.from_directory(checkpoint_dir)`, and calls `report_fn(metrics, checkpoint=checkpoint)`. The default `report_fn` is `ray.tune.report`.

`ray[tune]` 2.51 does not ship `ray.air.checkpoint` or `ray.air.session`, and importing Tune requires `pydantic`, which that extra does not install. The trainer uses `ray.tune.Checkpoint`, `ray.tune.get_checkpoint`, and `ray.tune.report`. `pydantic` is a direct dependency.

### run_epochs

```text
run_epochs(
    model, optimizer, criterion, train_loader, val_loader, device, epochs,
    prepare_batch,
    log_every=None,
    report_accuracy=False,
    after_epoch=None,
    report_fn=None,
) -> dict
```

`prepare_batch(inputs, labels, device)` returns the batch tensors the forward pass should see.

The epoch loop is `for epoch in range(epochs)`. Training batches are enumerated from 0.

For each epoch:

1. Set `running_loss = 0.0` and `epoch_steps = 0`.
2. For each training batch, call `prepare_batch`, then `optimizer.zero_grad()`, forward, the given criterion, `backward`, and `optimizer.step()`. Add `loss.item()` to `running_loss` and increment `epoch_steps`.
3. When `log_every` is set and the zero-based batch index `i` satisfies `i % log_every == log_every - 1`, print `[%d, %5d] loss: %.3f` with `(epoch + 1, i + 1, running_loss / epoch_steps)`, then set `running_loss = 0.0`. Leave `epoch_steps` accumulated for the rest of that epoch.
4. Under `torch.no_grad()`, walk the validation loader. Move each batch with `prepare_batch`. Predicted class is `outputs.argmax(dim=1)`. Accuracy is `correct / total`, where `total` is the sum of `labels.size(0)`. Validation loss is the sum of `loss.cpu().numpy()` divided by the number of validation batches.
5. Build metrics `{"loss": val_loss}`. When `report_accuracy` is true, include `"accuracy": correct / total`.
6. Call `report` with those metrics.
7. When `after_epoch` is set, call `after_epoch(model)` after `report`.

Return the metrics dict from the last epoch.

### fit

```text
fit(
    trainable, param_space, *,
    num_samples, max_num_epochs, gpus_per_trial,
    cpus_per_trial=2, trainable_params=None,
)
```

`fit` treats `trainable_params=None` as an empty dict. It builds an `ASHAScheduler` with `max_t=max_num_epochs`, `grace_period=1`, and `reduction_factor=2`. It launches `tune.Tuner` on `tune.with_parameters(trainable, trainer=self, **trainable_params)`, requesting `cpus_per_trial` CPUs and `gpus_per_trial` GPUs. `TuneConfig` uses metric `loss`, mode `min`, that scheduler, and `num_samples`. `fit` returns `tuner.fit()`.

`trainable` is a module-level function so Ray workers can import it. `trainer` is passed by `fit`. Extra arguments, such as the heart CSV path, go in `trainable_params`.

## CIFAR experiment

`cifar.py` keeps `Net` and `load_data`. `Net(l1=120, l2=84)` is the current convolutional network: conv 3→6, pool, conv 6→16, pool, then linear layers `16 * 5 * 5 → l1 → l2 → 10`, with ReLU on every layer except the last. `load_data` keeps the `FileLock` at `~/.data.lock`, the CIFAR-10 download into the given directory, and normalization `(0.5, 0.5, 0.5)`.

`train_cifar(config, trainer)`:

- Builds `Net(config["l1"], config["l2"])`.
- Calls `trainer.place_model`.
- Uses `optim.SGD` with `lr=config["lr"]` and `momentum=0.9`.
- Calls `trainer.load_checkpoint`.
- Loads data from `os.path.abspath("./data")`.
- Splits the train set 80/20 with `random_split`.
- Builds shuffled train and val loaders with `batch_size=int(config["batch_size"])` and `num_workers=8`.
- Constructs `nn.CrossEntropyLoss()` and passes it to `run_epochs`.
- Calls `trainer.run_epochs` for 10 epochs with `log_every=2000` and `report_accuracy=True`.
- `prepare_batch` moves inputs and labels onto `device` and does not cast them.
- Prints `Finished Training` after `run_epochs`.

`test_best_model(best_result)` builds a plain `Net` from the best config, moves it to `cuda:0` when CUDA is available and to `cpu` otherwise, loads `checkpoint.pt` through `RayTuneTrainer.read_checkpoint`, and evaluates the CIFAR-10 test set with batch size 4, `shuffle=False`, and `num_workers=2`. It prints `Best trial test set accuracy: {}`.

`main(num_samples=10, max_num_epochs=10, gpus_per_trial=2)` uses this search space:

- `l1`: `tune.sample_from(lambda _: 2 ** np.random.randint(2, 9))`
- `l2`: the same sampler
- `lr`: `tune.loguniform(1e-4, 1e-1)`
- `batch_size`: `tune.choice([2, 4, 8, 16])`

It fits `train_cifar` with checkpoint directory `my_model`, then prints:

- `Best trial config: {}`
- `Best trial final validation loss: {}`
- `Best trial final validation accuracy: {}`

The values are `best_result.config`, `best_result.metrics["loss"]`, and `best_result.metrics["accuracy"]`. It then calls `test_best_model`.

The module-level guard `if __name__ == "__main__"` calls `main(num_samples=2, max_num_epochs=2, gpus_per_trial=0)`. Importing the module does not start Tune.

## Heart experiment

`heart.py` keeps the tabular dataset and `Net`. `Net` takes `n_unit`, uses 13 inputs, maps to `n_unit` then to 2 outputs, and applies Leaky ReLU on both layers. `Net.in_features` stays `13`. The dataset class is named `HeartDataset`. It keeps `classes`, `__len__`, `get_batch_labels`, `get_batch_features`, and `__getitem__`. Labels stay `0 if label == 0 else 1`. Features stay every column except `target`. `get_batch_labels` and `get_batch_features` still return `np.array` values.

These unused functions are not moved: `build_model`, `build_model_custom`, and `objective`.

`load_heart(csv_path)` reads the CSV, applies `pd.get_dummies`, prints `df2: {df.head()}`, and splits with `train_test_split(df, test_size=0.2, random_state=42)`. Train and val loaders use batch size 2. The train loader is shuffled.

The default CSV path is `/wdd0/castiel_workspace/mlops-hyperparamtuning-examples/mlops-hyperparamtuning-examples/data/01_raw/heart.csv`.

`train_heart(config, trainer, csv_path)`:

- Builds `Net(config["n_unit"])`.
- Calls `trainer.place_model`.
- Builds the optimizer with `getattr(optim, config["optimizer"])(model.parameters(), lr=config["lr"])`.
- Calls `trainer.load_checkpoint`.
- Constructs `nn.CrossEntropyLoss()` and passes it to `run_epochs`.
- Calls `trainer.run_epochs` for 1 epoch with `report_accuracy=False`.
- `prepare_batch` moves tensors to `device`, casts inputs with `.float()`, and casts labels with `.long()`.
- `after_epoch` prints each parameter as `parameter {parameter}: {parameter.data}` followed by a blank line.

`main(csv_path=DEFAULT_HEART_CSV, num_samples=2, max_num_epochs=2, gpus_per_trial=2)` sets `TUNE_DISABLE_STRICT_METRIC_CHECKING` to `1`, calls `ray.init(ignore_reinit_error=True)`, fits `train_heart` with checkpoint directory `ray_kedro_model` and `trainable_params={"csv_path": csv_path}`, prints `results.get_best_result("loss", "min").config`, then calls `ray.shutdown()`. `ray.shutdown()` runs only after `fit` returns. Search space:

- `lr`: `tune.loguniform(1e-5, 1e-1)`
- `optimizer`: `tune.choice(["Adam", "RMSprop", "SGD"])`
- `n_unit`: `tune.choice([12, 13])`

The module-level guard `if __name__ == "__main__"` calls `main()` with those defaults. Importing the module does not start Tune or set the environment variable.

The trainable does not return validation accuracy. The previous return value was unused by the tuner.

## Data flow

```mermaid
flowchart TD
    subgraph package ["ray_actor_oom"]
        cifarMain["cifar.main"] --> fitC["RayTuneTrainer.fit"]
        heartMain["heart.main"] --> fitH["RayTuneTrainer.fit"]
        fitC --> trainC["train_cifar"]
        fitH --> trainH["train_heart"]
        trainC --> place["place_model"]
        trainH --> place
        trainC --> epochs["run_epochs"]
        trainH --> epochs
        epochs --> report["report"]
        fitC --> testBest["test_best_model"]
        testBest --> readCp["read_checkpoint"]
    end
    trainC --> cifarData["CIFAR-10"]
    trainH --> heartData["heart.csv"]
```

## Error handling

Missing files, `torch.load` failures, and Tune failures propagate as they do today. No new validation or fallback is added. An empty validation loader still divides by zero.

## Tests

`tests/test_trainer.py` uses `unittest`. Tests call the class directly and do not call `fit`, download CIFAR-10, or read the heart CSV.

1. `place_model` returns `cuda:0` when CUDA is available and `cpu` otherwise, and every parameter device matches that device.
2. `write_checkpoint` then `read_checkpoint` restores the saved model and optimizer state dicts.
3. `run_epochs` on a tiny linear model and a handful of synthetic batches, with a `report_fn` that records metrics, writes `checkpoint.pt`, reports a finite `loss`, and includes `accuracy` only when `report_accuracy` is true.
4. With `log_every` equal to the training loader length, one epoch prints one line in the `[%d, %5d] loss: %.3f` form.

## Commands

From the repository root, after `pip install -e .`:

```bash
python -m ray_actor_oom.cifar
python -m ray_actor_oom.heart
python -m unittest discover -s tests
```

`README.md` is updated to this layout, this diagram, and these commands.

## Out of scope

No change to search spaces, epoch counts, batch sizes, resource requests, checkpoint directory names, the CIFAR test evaluation, or the heart CSV default path. No Kedro pipeline. No live Ray cluster test.
