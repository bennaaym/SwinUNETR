import os
import random
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from utils.checkpoint import atomic_save_checkpoint, build_training_checkpoint, load_training_checkpoint


class TrainingCheckpointTests(unittest.TestCase):
    def test_complete_state_round_trip_and_next_epoch(self):
        random.seed(11)
        np.random.seed(12)
        torch.manual_seed(13)
        args = SimpleNamespace(
            distributed=False,
            amp=False,
            fold=2,
            experiment_name="checkpoint_test",
            max_epochs=20,
        )

        model = torch.nn.Linear(3, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)
        optimizer.zero_grad()
        model(torch.ones(1, 3)).sum().backward()
        optimizer.step()
        scheduler.step()

        checkpoint = build_training_checkpoint(
            model, optimizer, scheduler, None, epoch=7, best_metric=0.75, best_epoch=5, args=args
        )
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "checkpoint_latest.pt")
            atomic_save_checkpoint(checkpoint, path)
            self.assertTrue(os.path.isfile(path))
            self.assertFalse(os.path.exists(path + ".tmp"))

            expected_python = random.random()
            expected_numpy = np.random.random()
            expected_torch = torch.rand(1)

            restored_model = torch.nn.Linear(3, 2)
            restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=9e-2)
            restored_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(restored_optimizer, T_max=20)
            result = load_training_checkpoint(
                path, restored_model, restored_optimizer, restored_scheduler, None, args
            )

        self.assertEqual(result["start_epoch"], 8)
        self.assertEqual(result["best_metric"], 0.75)
        self.assertEqual(result["best_epoch"], 5)
        self.assertEqual(restored_scheduler.state_dict(), scheduler.state_dict())
        self.assertEqual(restored_optimizer.param_groups[0]["lr"], optimizer.param_groups[0]["lr"])
        for saved, restored in zip(model.parameters(), restored_model.parameters()):
            self.assertTrue(torch.equal(saved, restored))
        self.assertEqual(random.random(), expected_python)
        self.assertEqual(np.random.random(), expected_numpy)
        self.assertTrue(torch.equal(torch.rand(1), expected_torch))


if __name__ == "__main__":
    unittest.main()
