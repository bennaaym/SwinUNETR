import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from o8_predicted_vs_true_48 import (
    CONFIGURATIONS,
    PredictedVsTrue48Evaluator,
    _gain_recovery,
)


def _observed_features():
    one = torch.ones((1, 1, 1, 1, 1))
    return {
        "deep": one.clone(),
        "skip3": one.clone(),
        "enc3": one.clone(),
        "24": one.clone(),
        "48": one.clone(),
        "96": one.clone(),
    }


class Mapper24(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, observed):
        self.calls += 1
        return 2.0 * observed, None, observed


class Mapper48(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.last_context = None

    def forward(self, observed, coarse_context):
        self.calls += 1
        self.last_context = coarse_context
        aligned = coarse_context.clone()
        return observed + coarse_context, aligned, observed


class CountingProjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, value):
        self.calls += 1
        return 2.0 * value


class O8PredictedVsTrueTests(unittest.TestCase):
    def setUp(self):
        self.mapper24 = Mapper24()
        self.mapper48 = Mapper48()
        self.projection = CountingProjection()
        completion = SimpleNamespace(
            latent_mappers={"24": self.mapper24, "48": self.mapper48},
            latent_fusions={
                "48": SimpleNamespace(pseudo_projection=self.projection)
            },
        )
        self.evaluator = PredictedVsTrue48Evaluator(completion, object())

    def _paired(self, t1c):
        return torch.tensor([1.0, 3.0, 4.0, t1c]).reshape(1, 4, 1, 1, 1)

    def test_configuration_grid_has_baseline_three_oracle_and_three_predicted(self):
        self.assertEqual(len(CONFIGURATIONS), 7)
        self.assertEqual([item[1] for item in CONFIGURATIONS].count("oracle"), 3)
        self.assertEqual([item[1] for item in CONFIGURATIONS].count("predicted"), 3)

    @patch(
        "o8_predicted_vs_true_48._decode",
        side_effect=lambda model, features: sum(features[s] for s in ("24", "48", "96")),
    )
    @patch(
        "o8_predicted_vs_true_48._encode_teacher_48",
        side_effect=lambda model, inputs: inputs[:, 1:2].clone(),
    )
    @patch(
        "o8_predicted_vs_true_48._encode_all",
        side_effect=lambda model, inputs: _observed_features(),
    )
    def test_predicted_source_uses_24_context_but_only_injects_48(
        self, encode_all, encode_teacher, decode
    ):
        logits = self.evaluator.predict_patch(
            self._paired(5.0), "predicted", "predicted", 0.20
        )
        self.assertEqual(encode_all.call_args.args[1].shape[1], 3)
        self.assertEqual(self.mapper24.calls, 1)
        self.assertEqual(self.mapper48.calls, 1)
        self.assertTrue(torch.equal(self.mapper48.last_context, torch.full_like(
            self.mapper48.last_context, 2.0
        )))
        self.assertEqual(self.projection.calls, 2)  # true and predicted use one module
        decoded = decode.call_args.args[1]
        self.assertTrue(torch.equal(decoded["24"], torch.ones_like(decoded["24"])))
        self.assertTrue(torch.equal(decoded["96"], torch.ones_like(decoded["96"])))
        self.assertTrue(torch.allclose(decoded["48"], torch.full_like(decoded["48"], 2.2)))
        self.assertTrue(torch.allclose(logits, torch.full_like(logits, 4.2)))
        self.assertEqual(encode_teacher.call_count, 2)
        full_input = encode_teacher.call_args_list[0].args[1]
        missing_input = encode_teacher.call_args_list[1].args[1]
        self.assertTrue(torch.equal(full_input.flatten(), torch.tensor([1., 5., 3., 4.])))
        self.assertEqual(torch.count_nonzero(missing_input[:, 1:2]).item(), 0)

    @patch(
        "o8_predicted_vs_true_48._decode",
        side_effect=lambda model, features: sum(features[s] for s in ("24", "48", "96")),
    )
    @patch(
        "o8_predicted_vs_true_48._encode_teacher_48",
        side_effect=lambda model, inputs: inputs[:, 1:2].clone(),
    )
    @patch(
        "o8_predicted_vs_true_48._encode_all",
        side_effect=lambda model, inputs: _observed_features(),
    )
    def test_predicted_segmentation_is_independent_of_t1c_diagnostic_target(
        self, _encode_all, _encode_teacher, _decode
    ):
        first = self.evaluator.predict_patch(
            self._paired(2.0), "predicted_a", "predicted", 0.10
        )
        second = self.evaluator.predict_patch(
            self._paired(9.0), "predicted_b", "predicted", 0.10
        )
        self.assertTrue(torch.equal(first, second))

    @patch(
        "o8_predicted_vs_true_48._decode",
        side_effect=lambda model, features: sum(features[s] for s in ("24", "48", "96")),
    )
    @patch("o8_predicted_vs_true_48._encode_teacher_48")
    @patch(
        "o8_predicted_vs_true_48._encode_all",
        side_effect=lambda model, inputs: _observed_features(),
    )
    def test_baseline_bypasses_teacher_mappers_and_projection(
        self, _encode_all, encode_teacher, _decode
    ):
        logits = self.evaluator.predict_patch(
            self._paired(5.0), "baseline", "none", 0.0
        )
        self.assertTrue(torch.equal(logits, torch.full_like(logits, 3.0)))
        self.assertEqual(self.mapper24.calls, 0)
        self.assertEqual(self.mapper48.calls, 0)
        self.assertEqual(self.projection.calls, 0)
        encode_teacher.assert_not_called()
        self.assertEqual(self.evaluator.baseline_max_absolute_logit_error, 0.0)

    def test_negative_gain_recovery_is_not_success(self):
        configurations = {
            "baseline": {"ET_TC_mean": 0.40},
            "O8-oracle-0.20": {"ET_TC_mean": 0.42},
            "O8-predicted-0.20": {"ET_TC_mean": 0.39},
        }
        recovery = _gain_recovery(configurations)["0.20"]
        self.assertLess(recovery["gain_recovery_ratio"], 0.0)
        self.assertFalse(recovery["successful_positive_recovery"])


if __name__ == "__main__":
    unittest.main()
