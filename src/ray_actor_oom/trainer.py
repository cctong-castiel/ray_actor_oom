import os

import torch
import torch.nn as nn
from ray import tune
from ray.tune import Checkpoint
from ray.tune.schedulers import ASHAScheduler


class RayTuneTrainer:
    def __init__(self, checkpoint_dir):
        self.checkpoint_dir = checkpoint_dir

    def place_model(self, model):
        if torch.cuda.is_available():
            device = torch.device("cuda:0")
            if torch.cuda.device_count() > 1:
                model = nn.DataParallel(model)
        else:
            device = torch.device("cpu")
        model.to(device)
        return model, device

    def write_checkpoint(self, model, optimizer):
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        path = os.path.join(self.checkpoint_dir, "checkpoint.pt")
        torch.save((model.state_dict(), optimizer.state_dict()), path)

    @staticmethod
    def read_checkpoint(path):
        return torch.load(path)

    def load_checkpoint(self, model, optimizer):
        loaded_checkpoint = tune.get_checkpoint()
        if not loaded_checkpoint:
            return
        with loaded_checkpoint.as_directory() as loaded_checkpoint_dir:
            model_state, optimizer_state = RayTuneTrainer.read_checkpoint(
                os.path.join(loaded_checkpoint_dir, "checkpoint.pt")
            )
        model.load_state_dict(model_state)
        optimizer.load_state_dict(optimizer_state)

    def report(self, model, optimizer, metrics, report_fn=None):
        self.write_checkpoint(model, optimizer)
        checkpoint = Checkpoint.from_directory(self.checkpoint_dir)
        if report_fn is None:
            report_fn = tune.report
        report_fn(metrics, checkpoint=checkpoint)

    def run_epochs(
        self,
        model,
        optimizer,
        criterion,
        train_loader,
        val_loader,
        device,
        epochs,
        prepare_batch,
        log_every=None,
        report_accuracy=False,
        after_epoch=None,
        report_fn=None,
    ):
        last_metrics = None
        for epoch in range(epochs):
            running_loss = 0.0
            epoch_steps = 0
            for i, batch in enumerate(train_loader):
                inputs, labels = prepare_batch(batch[0], batch[1], device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                epoch_steps += 1
                if log_every is not None and i % log_every == log_every - 1:
                    print(
                        "[%d, %5d] loss: %.3f"
                        % (epoch + 1, i + 1, running_loss / epoch_steps)
                    )
                    running_loss = 0.0

            val_loss = 0.0
            val_steps = 0
            total = 0
            correct = 0
            with torch.no_grad():
                for batch in val_loader:
                    inputs, labels = prepare_batch(batch[0], batch[1], device)
                    outputs = model(inputs)
                    predicted = outputs.argmax(dim=1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
                    loss = criterion(outputs, labels)
                    val_loss += loss.cpu().numpy()
                    val_steps += 1

            metrics = {"loss": val_loss / val_steps}
            if report_accuracy:
                metrics["accuracy"] = correct / total
            self.report(model, optimizer, metrics, report_fn=report_fn)
            if after_epoch is not None:
                after_epoch(model)
            last_metrics = metrics
        return last_metrics

    def fit(
        self,
        trainable,
        param_space,
        *,
        num_samples,
        max_num_epochs,
        gpus_per_trial,
        cpus_per_trial=2,
        trainable_params=None,
    ):
        if trainable_params is None:
            trainable_params = {}
        scheduler = ASHAScheduler(
            max_t=max_num_epochs,
            grace_period=1,
            reduction_factor=2,
        )
        tuner = tune.Tuner(
            tune.with_resources(
                tune.with_parameters(trainable, trainer=self, **trainable_params),
                resources={"cpu": cpus_per_trial, "gpu": gpus_per_trial},
            ),
            param_space=param_space,
            tune_config=tune.TuneConfig(
                metric="loss",
                mode="min",
                scheduler=scheduler,
                num_samples=num_samples,
            ),
        )
        return tuner.fit()
