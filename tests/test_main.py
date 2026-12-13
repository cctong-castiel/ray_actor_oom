import unittest

from ray_actor_oom.main import parse_args, run


class MainTest(unittest.TestCase):
    def test_parse_dataset_choice(self):
        self.assertEqual(parse_args(["--dataset", "cifar"]).dataset, "cifar")
        self.assertEqual(parse_args(["--dataset", "heart"]).dataset, "heart")

    def test_unknown_dataset_is_rejected(self):
        with self.assertRaises(SystemExit):
            parse_args(["--dataset", "other"])

    def test_cifar_choice_starts_cifar_tune_entry(self):
        calls = []

        def cifar_main(**kwargs):
            calls.append(kwargs)

        run(
            "cifar",
            cifar_main=cifar_main,
            heart_main=self._fail_if_called,
        )
        self.assertEqual(
            calls,
            [{"num_samples": 2, "max_num_epochs": 2, "gpus_per_trial": 0}],
        )

    def test_heart_choice_starts_heart_tune_entry(self):
        calls = []

        def heart_main():
            calls.append("heart")

        run(
            "heart",
            cifar_main=self._fail_if_called,
            heart_main=heart_main,
        )
        self.assertEqual(calls, ["heart"])

    def _fail_if_called(self, **kwargs):
        raise AssertionError("unexpected training call: {}".format(kwargs))


if __name__ == "__main__":
    unittest.main()
