import math
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ray_actor_oom.trainer import RayTuneTrainer


def _prepare_batch(inputs, labels, device):
    return inputs.to(device), labels.to(device)


def _synthetic_loaders(features, batch_size):
    inputs = torch.randn(4, features)
    labels = torch.randint(0, 2, (4,))
    dataset = TensorDataset(inputs, labels)
    loader = DataLoader(dataset, batch_size=batch_size)
    return loader, loader


class RayTuneTrainerTest(unittest.TestCase):
    def test_place_model_uses_cuda_when_available(self):
        trainer = RayTuneTrainer("unused")
        model = nn.Linear(3, 2)
        placed, device = trainer.place_model(model)
        expected = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.assertEqual(device, expected)
        for parameter in placed.parameters():
            self.assertEqual(parameter.device, expected)

    def test_checkpoint_round_trip_restores_model_and_optimizer(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = RayTuneTrainer(directory)
            model = nn.Linear(2, 1)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            inputs = torch.randn(3, 2)
            target = torch.randn(3, 1)
            loss = nn.MSELoss()(model(inputs), target)
            loss.backward()
            optimizer.step()

            trainer.write_checkpoint(model, optimizer)
            path = os.path.join(directory, "checkpoint.pt")
            model_state, optimizer_state = RayTuneTrainer.read_checkpoint(path)

            restored = nn.Linear(2, 1)
            restored_optimizer = torch.optim.SGD(restored.parameters(), lr=0.1)
            restored.load_state_dict(model_state)
            restored_optimizer.load_state_dict(optimizer_state)

            self.assertTrue(torch.equal(restored.weight, model.weight))
            self.assertTrue(torch.equal(restored.bias, model.bias))
            for key, value in optimizer.state_dict()["state"].items():
                loaded = restored_optimizer.state_dict()["state"][key]
                for state_name, tensor in value.items():
                    if torch.is_tensor(tensor):
                        self.assertTrue(torch.equal(loaded[state_name], tensor))
                    else:
                        self.assertEqual(loaded[state_name], tensor)

    def test_run_epochs_reports_finite_loss_and_optional_accuracy(self):
        with tempfile.TemporaryDirectory() as directory:
            without_accuracy = os.path.join(directory, "loss-only")
            with_accuracy = os.path.join(directory, "with-accuracy")
            loss_only = self._run_once(without_accuracy, report_accuracy=False)
            reported = self._run_once(with_accuracy, report_accuracy=True)

            self.assertTrue(math.isfinite(float(loss_only["loss"])))
            self.assertNotIn("accuracy", loss_only)
            self.assertTrue(os.path.isfile(os.path.join(without_accuracy, "checkpoint.pt")))

            self.assertTrue(math.isfinite(float(reported["loss"])))
            self.assertIn("accuracy", reported)
            self.assertGreaterEqual(reported["accuracy"], 0.0)
            self.assertLessEqual(reported["accuracy"], 1.0)
            self.assertTrue(os.path.isfile(os.path.join(with_accuracy, "checkpoint.pt")))

    def test_log_every_prints_one_training_line(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer, model, optimizer, criterion, loader, _val_loader, device = (
                self._setup(directory)
            )
            buffer = StringIO()
            with redirect_stdout(buffer):
                trainer.run_epochs(
                    model,
                    optimizer,
                    criterion,
                    loader,
                    loader,
                    device,
                    epochs=1,
                    prepare_batch=_prepare_batch,
                    log_every=len(loader),
                    report_fn=lambda metrics, checkpoint: None,
                )
            lines = buffer.getvalue().strip().splitlines()
            self.assertEqual(len(lines), 1)
            self.assertRegex(lines[0], r"^\[\d+, +\d+\] loss: \d+\.\d{3}$")

    def _setup(self, directory):
        trainer = RayTuneTrainer(directory)
        model, device = trainer.place_model(nn.Linear(4, 2))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        criterion = nn.CrossEntropyLoss()
        train_loader, val_loader = _synthetic_loaders(features=4, batch_size=2)
        return trainer, model, optimizer, criterion, train_loader, val_loader, device

    def _run_once(self, directory, report_accuracy):
        trainer, model, optimizer, criterion, train_loader, val_loader, device = (
            self._setup(directory)
        )
        recorded = []

        def report_fn(metrics, checkpoint):
            recorded.append(metrics)

        trainer.run_epochs(
            model,
            optimizer,
            criterion,
            train_loader,
            val_loader,
            device,
            epochs=1,
            prepare_batch=_prepare_batch,
            report_accuracy=report_accuracy,
            report_fn=report_fn,
        )
        self.assertEqual(len(recorded), 1)
        return recorded[0]


if __name__ == "__main__":
    unittest.main()
