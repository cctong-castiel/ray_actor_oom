# ray_actor_oom

An importable package of two Ray Tune experiments. `RayTuneTrainer` places a PyTorch model on CUDA or CPU, saves and loads checkpoints, runs the train and validation loop, and launches an `ASHAScheduler` search. `cifar` trains a convolutional network on CIFAR-10. `heart` trains a feed-forward network on `data/heart.csv`.

| Module | Role |
| --- | --- |
| `ray_actor_oom.trainer.RayTuneTrainer` | Device placement, `checkpoint.pt` save and load, epoch loop, and `tune.Tuner` launch. Each trial requests 2 CPUs by default. |
| `ray_actor_oom.cifar` | Samples `l1`, `l2`, `lr`, and `batch_size`, trains `Net` for 10 epochs, and evaluates the best checkpoint on the CIFAR-10 test set. `python -m ray_actor_oom.cifar` calls `main(num_samples=2, max_num_epochs=2, gpus_per_trial=0)`. |
| `ray_actor_oom.heart` | Samples `lr`, `optimizer`, and `n_unit`, trains `Net` for 1 epoch, and prints the best trial config. `main` sets `TUNE_DISABLE_STRICT_METRIC_CHECKING` to `1`, calls `ray.init`, then `ray.shutdown` after the search returns. |

## Folder structure

```text
.
├── .gitignore
├── README.md
├── pyproject.toml
├── data/
│   └── heart.csv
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

## Architecture diagram of the repository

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

`load_data` downloads CIFAR-10 into `./data` under a `FileLock` at `~/.data.lock`. CIFAR checkpoints go to `my_model/checkpoint.pt`. `load_heart` reads `data/heart.csv` unless `main` is given another `csv_path`. Heart checkpoints go to `ray_kedro_model/checkpoint.pt`. Training uses `cuda:0` when CUDA is available, and `DataParallel` when more than one CUDA device is present.

## Commands

Run from the repository root.

Install the package and its dependencies:

```bash
pip install -e .
```

Start the CIFAR-10 search. The first run downloads CIFAR-10 into `./data`. Tune starts Ray, runs 2 CPU trials, and can stop a trial after 2 reported iterations:

```bash
python -m ray_actor_oom.cifar
```

Start the heart-disease search. `main` reads `data/heart.csv`, runs 2 trials, and requests 2 GPUs per trial:

```bash
python -m ray_actor_oom.heart
```

A machine with fewer than 2 GPUs cannot schedule those trials. Call `main` with `gpus_per_trial=0` to run them on CPU:

```bash
python -c "from ray_actor_oom.heart import main; main(gpus_per_trial=0)"
```

Run the trainer unit tests:

```bash
python -m unittest discover -s tests
```

## CIFAR-10

`cifar.py` downloads the CIFAR-10 image set through `torchvision.datasets.CIFAR10` into `./data`. Each image is a 32×32 color photo. The label is one of 10 object classes, and `Net` ends in a layer with 10 outputs. The standard split is 50,000 training images and 10,000 test images.

Pixels are scaled to tensors and normalized with mean and standard deviation `0.5` on each channel. A trial does not train on all 50,000 images. `random_split` keeps 80% for training and 20% for validation. The 10,000-image test set is used only after the search, when `test_best_model` scores the checkpoint with the lowest validation loss.

Tune tries combinations of hidden widths `l1` and `l2` (powers of two from 4 through 256), learning rate, and batch size. Each trial trains for up to 10 epochs with SGD and writes `my_model/checkpoint.pt`.

## Heart disease

`heart.py` reads `data/heart.csv`: 1,025 rows and 14 columns. Thirteen columns are inputs. `target` is the label, with 499 zeros and 526 ones. `HeartDataset` keeps `0` as class 0 and maps every other value to class 1. `pd.get_dummies` does not add columns here, because every field is already numeric, so the model still sees 13 inputs.

| Column | What it records | Distinct values |
| --- | --- | --- |
| `age` | Age in years | 41 |
| `sex` | Sex code | 2 |
| `cp` | Chest-pain type | 4 |
| `trestbps` | Resting blood pressure | 49 |
| `chol` | Serum cholesterol | 152 |
| `fbs` | Fasting blood sugar flag | 2 |
| `restecg` | Resting ECG result | 3 |
| `thalach` | Maximum heart rate | 91 |
| `exang` | Exercise-induced angina flag | 2 |
| `oldpeak` | ST depression from exercise | 40 |
| `slope` | Slope of the peak exercise ST segment | 3 |
| `ca` | Number of major vessels seen by fluoroscopy | 5 |
| `thal` | Thalassemia code | 4 |
| `target` | Binary disease label | 2 |

The file is split 80/20 with `random_state=42`. `Net` is a two-layer network, 13 inputs to `n_unit` units to 2 outputs. Tune tries learning rate, optimizer (`Adam`, `RMSprop`, or `SGD`), and `n_unit` of 12 or 13. Each trial trains for 1 epoch and writes `ray_kedro_model/checkpoint.pt`. The search prints the config with the lowest validation loss and does not score a held-out test set.

## How a run uses Ray Tune and training

Training and tuning are one process. `RayTuneTrainer.fit` starts a `tune.Tuner` with an `ASHAScheduler` (`grace_period=1`, `reduction_factor=2`). Tune launches one trial per sample. Inside the trial, `run_epochs` runs the PyTorch loop, then `tune.report` sends validation loss and a checkpoint back to Tune. ASHA uses those reports to stop weaker trials. The checkpoint object comes from `ray.tune.Checkpoint`, which sits on Ray Train's checkpoint type. This repository does not create a `TorchTrainer` or a Ray Train worker group.
