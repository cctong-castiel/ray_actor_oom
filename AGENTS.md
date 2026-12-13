# AGENTS.md

Guidance for coding agents working in this repository.

## Project

`ray-actor-oom` is a Python package of two Ray Tune experiments. `RayTuneTrainer` places a PyTorch model, saves and loads `checkpoint.pt`, runs the epoch loop, and launches an `ASHAScheduler` search. `cifar.py` and `heart.py` each own their model, data, and search space. The package does not create a Ray Train `TorchTrainer`.

Python `>=3.9`. Install from the repository root with `pip install -e .`.

## Layout

```text
src/ray_actor_oom/trainer.py   # RayTuneTrainer
src/ray_actor_oom/cifar.py     # CIFAR-10 experiment
src/ray_actor_oom/heart.py     # heart.csv experiment
src/ray_actor_oom/main.py      # --dataset cifar|heart
tests/test_trainer.py
tests/test_main.py
data/heart.csv
```

Keep shared training behavior in `RayTuneTrainer`. Keep dataset-specific code in `cifar.py` or `heart.py`. Put imports at the top of the module.

## Commands

Run from the repository root.

```bash
pip install -e .
python -m unittest discover -s tests
python -m ray_actor_oom.main --dataset cifar
python -m ray_actor_oom.main --dataset heart
```

`cifar` calls `cifar.main(num_samples=2, max_num_epochs=2, gpus_per_trial=0)`. The first run downloads CIFAR-10 into `./data`. Checkpoints go to `my_model/checkpoint.pt`.

`heart` calls `heart.main()`, which reads `data/heart.csv`, requests 2 GPUs per trial, and writes `ray_kedro_model/checkpoint.pt`. Use `heart.main(gpus_per_trial=0)` when the machine has fewer than 2 GPUs.

There is no Makefile. Do not add `make install` or `make test` calls.

## Tests

`tests/test_main.py` checks that `--dataset` selects the matching entry. Pass stand-in callables into `run`. Do not let that test call the real `fit`.

`tests/test_trainer.py` uses a few random tensors and one epoch. It must not call `fit`, download CIFAR-10, or read `data/heart.csv`.

A green unit-test run does not mean a Ray Tune search succeeded.

## Workflows

`.github/workflows/ci.yaml` and `.github/workflows/cd.yaml` install the package and run `python -m unittest discover -s tests`.

`cd.yaml` does not build a wheel or upload to S3. Do not add AWS credentials or an S3 sync unless asked.

The Snyk steps call `snyk code test` and `snyk test --file=pyproject.toml`. Do not set `secrets.SNYK_TOKEN` in those workflows unless asked. The Snyk CLI still needs a token saved by `snyk auth`, or `SNYK_TOKEN` in the environment, before a scan can succeed.
