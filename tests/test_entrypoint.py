"""Keep public commands paired with the released artifacts and runnable recipes."""
from pathlib import Path
import unittest
from unittest.mock import patch

import run


class EntryPointTests(unittest.TestCase):
    def dispatch(self, *args):
        # execve replaces the process on success.
        with patch.object(run, "execute", side_effect=SystemExit) as execute:
            with self.assertRaises(SystemExit):
                run.main(list(args))
        module, options = execute.call_args.args
        return module, [str(option) for option in options]

    def test_test_uses_the_dataset_checkpoint_pair(self):
        for dataset in run.DATASETS:
            with self.subTest(dataset=dataset):
                module, options = self.dispatch("test", dataset, "--max-samples", "1")
                self.assertEqual(module, "repoint.evaluation." + ("behave" if dataset == "behave" else "native"))
                for flag, filename in [("--repoint-checkpoint", "bridge.pt"), ("--regressor-checkpoint", "regressor.pt")]:
                    self.assertEqual(options[options.index(flag) + 1], str(run.ROOT / "checkpoints" / dataset / filename))
                self.assertEqual(options[-2:], ["--max-samples", "1"])

    def test_ablation_and_pretraining_recipes_exist(self):
        for cmd, names in (("ablate", run.ABLATIONS), ("pretrain", ["synthetic_300", "synthetic_1000"])):
            for name in names:
                with self.subTest(cmd=cmd, name=name):
                    module, options = self.dispatch(cmd, name)
                    self.assertEqual(module, "repoint.training.bridge")
                    self.assertTrue(Path(options[options.index("--config") + 1]).is_file())

    def test_geometry_commands_use_separate_source_and_training_directories(self):
        for dataset in run.DATASETS:
            export, args = self.dispatch("export-geometry", dataset)
            geometry = str(run.ROOT / "data" / dataset / "geometry")
            self.assertEqual(export, "scripts.prepare.geometry_export")
            self.assertEqual(args, ["--dataset", dataset, "--output", geometry])
            sample, args = self.dispatch("sample-pairs", dataset, "--num-points", "300")
            self.assertEqual(sample, "scripts.prepare.geometry_pairs")
            self.assertEqual(args, ["--dataset", dataset, "--input", geometry, "--output",
                                    str(run.ROOT / "data" / dataset / "bridge"), "--num-points", "300"])

    def test_matching_cache_options_are_forwarded(self):
        flags = ["--parent", "in", "--mode", "random_permutation", "--output", "out"]
        self.assertEqual(self.dispatch("prepare-matching", *flags), ("scripts.prepare.matching", flags))
