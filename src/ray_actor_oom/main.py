import argparse

from ray_actor_oom.cifar import main as cifar_tune
from ray_actor_oom.heart import main as heart_tune


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run Ray Tune training on the CIFAR-10 or heart dataset."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=("cifar", "heart"),
        help="Dataset to train.",
    )
    return parser.parse_args(argv)


def run(dataset, cifar_main=cifar_tune, heart_main=heart_tune):
    if dataset == "cifar":
        cifar_main(num_samples=2, max_num_epochs=2, gpus_per_trial=0)
        return
    if dataset == "heart":
        heart_main()
        return
    raise ValueError("Unknown dataset: {}".format(dataset))


def main(argv=None):
    args = parse_args(argv)
    run(args.dataset)


if __name__ == "__main__":
    main()
