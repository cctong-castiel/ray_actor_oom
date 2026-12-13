import os

import numpy as np
import pandas as pd
import ray
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from ray import tune
from sklearn.model_selection import train_test_split

from ray_actor_oom.trainer import RayTuneTrainer

DEFAULT_HEART_CSV = (
    "data/heart.csv"
)


class HeartDataset(torch.utils.data.Dataset):
    def __init__(self, df):
        self.labels = [0 if label == 0 else 1 for label in df["target"]]
        self.features = df.drop(columns=["target"], axis=1).values.tolist()

    def classes(self):
        return self.labels

    def __len__(self):
        return len(self.labels)

    def get_batch_labels(self, idx):
        return np.array(self.labels[idx])

    def get_batch_features(self, idx):
        return np.array(self.features[idx])

    def __getitem__(self, idx):
        batch_features = self.get_batch_features(idx)
        batch_y = self.get_batch_labels(idx)
        return batch_features, batch_y


class Net(nn.Module):
    in_features = 13

    def __init__(self, n_unit):
        super(Net, self).__init__()
        self.n_unit = n_unit
        self.layer1 = nn.Linear(self.in_features, self.n_unit)
        self.layer2 = nn.Linear(self.n_unit, 2)

    def forward(self, x):
        x = F.leaky_relu(self.layer1(x))
        x = F.leaky_relu(self.layer2(x))
        return x


def load_heart(csv_path):
    df = pd.read_csv(csv_path)
    df = pd.get_dummies(df)
    print(f"df2: {df.head()}")
    train_data, val_data = train_test_split(df, test_size=0.2, random_state=42)
    train, val = HeartDataset(train_data), HeartDataset(val_data)
    train_dataloader = torch.utils.data.DataLoader(train, batch_size=2, shuffle=True)
    val_dataloader = torch.utils.data.DataLoader(val, batch_size=2)
    return train_dataloader, val_dataloader


def _prepare_batch(inputs, labels, device):
    return inputs.to(device).float(), labels.to(device).long()


def _print_parameters(model):
    for parameter in model.parameters():
        print(f"parameter {parameter}: {parameter.data}\n")


def train_heart(config, trainer, csv_path):
    model = Net(config["n_unit"])
    model, device = trainer.place_model(model)
    criterion = nn.CrossEntropyLoss()
    optimizer = getattr(optim, config["optimizer"])(model.parameters(), lr=config["lr"])
    trainer.load_checkpoint(model, optimizer)
    train_dataloader, val_dataloader = load_heart(csv_path)
    trainer.run_epochs(
        model,
        optimizer,
        criterion,
        train_dataloader,
        val_dataloader,
        device,
        epochs=1,
        prepare_batch=_prepare_batch,
        report_accuracy=False,
        after_epoch=_print_parameters,
    )


def main(
    csv_path=DEFAULT_HEART_CSV,
    num_samples=2,
    max_num_epochs=2,
    gpus_per_trial=2,
):
    os.environ["TUNE_DISABLE_STRICT_METRIC_CHECKING"] = "1"
    ray.init(ignore_reinit_error=True)
    search_space = {
        "lr": tune.loguniform(1e-5, 1e-1),
        "optimizer": tune.choice(["Adam", "RMSprop", "SGD"]),
        "n_unit": tune.choice([12, 13]),
    }
    trainer = RayTuneTrainer("ray_kedro_model")
    results = trainer.fit(
        train_heart,
        search_space,
        num_samples=num_samples,
        max_num_epochs=max_num_epochs,
        gpus_per_trial=gpus_per_trial,
        trainable_params={"csv_path": csv_path},
    )
    print(results.get_best_result("loss", "min").config)
    ray.shutdown()


if __name__ == "__main__":
    main()
