import unittest
from unittest.mock import patch

import torch

from o7_full_feature_substitution import (
    HISTORICAL_B5,
    SCALES,
    VARIANTS,
    FullFeatureSubstitutionOracle,
)


def _specialist_features():
    value = torch.ones((1, 1, 1, 1, 1))
    return {
        "deep": value.clone(),
        "skip3": value.clone(),
        "enc3": value.clone(),
        **{scale: value.clone() for scale in SCALES},
    }


def _teacher_features():
    return {
        scale: torch.full((1, 1, 1, 1, 1), 2.0)
        for scale in SCALES
    }


class O7FullFeatureSubstitutionTests(unittest.TestCase):
    def setUp(self):
        self.oracle = FullFeatureSubstitutionOracle(object(), object())
        # Paired carrier is [T1n,T2w,T2f,T1c].
        self.paired = torch.tensor([1.0, 3.0, 4.0, 2.0]).reshape(1, 4, 1, 1, 1)

    def test_variant_grid_contains_all_requested_scale_combinations(self):
        self.assertEqual(
            VARIANTS,
            (
                ("baseline", ()),
                ("O7-24", ("24",)),
                ("O7-48", ("48",)),
                ("O7-96", ("96",)),
                ("O7-24-48", ("24", "48")),
                ("O7-24-96", ("24", "96")),
                ("O7-48-96", ("48", "96")),
                ("O7-all", SCALES),
            ),
        )

    @patch(
        "o7_full_feature_substitution._decode",
        side_effect=lambda model, features: sum(features[scale] for scale in SCALES),
    )
    @patch(
        "o7_full_feature_substitution._encode_injection_features",
        side_effect=lambda model, value: _teacher_features(),
    )
    @patch(
        "o7_full_feature_substitution._encode_all",
        side_effect=lambda model, value: _specialist_features(),
    )
    def test_o7_96_replaces_exact_tensor_and_preserves_modality_order(
        self, encode_specialist, encode_teacher, decode
    ):
        logits = self.oracle.predict_patch(self.paired, "O7-96", ("96",))

        specialist_input = encode_specialist.call_args.args[1]
        teacher_input = encode_teacher.call_args.args[1]
        self.assertEqual(specialist_input.shape[1], 3)
        self.assertTrue(torch.equal(
            specialist_input.flatten(), torch.tensor([1.0, 3.0, 4.0])
        ))
        self.assertTrue(torch.equal(
            teacher_input.flatten(), torch.tensor([1.0, 2.0, 3.0, 4.0])
        ))

        decoded = decode.call_args.args[1]
        self.assertTrue(torch.equal(decoded["24"], torch.ones_like(decoded["24"])))
        self.assertTrue(torch.equal(decoded["48"], torch.ones_like(decoded["48"])))
        self.assertTrue(torch.equal(decoded["96"], torch.full_like(decoded["96"], 2.0)))
        self.assertTrue(torch.equal(logits, torch.full_like(logits, 4.0)))
        stats = self.oracle.diagnostics["O7-96"]
        self.assertEqual(stats.value("norm_ratio_96"), 2.0)
        self.assertEqual(stats.value("cosine_similarity_96"), 1.0)

    @patch(
        "o7_full_feature_substitution._decode",
        side_effect=lambda model, features: sum(features[scale] for scale in SCALES),
    )
    @patch(
        "o7_full_feature_substitution._encode_injection_features",
        side_effect=lambda model, value: _teacher_features(),
    )
    @patch(
        "o7_full_feature_substitution._encode_all",
        side_effect=lambda model, value: _specialist_features(),
    )
    def test_baseline_uses_only_specialist_features_and_is_exact(
        self, _encode_specialist, _encode_teacher, decode
    ):
        logits = self.oracle.predict_patch(self.paired, "baseline", ())
        for call in decode.call_args_list:
            features = call.args[1]
            for scale in SCALES:
                self.assertTrue(torch.equal(features[scale], torch.ones_like(features[scale])))
        self.assertTrue(torch.equal(logits, torch.full_like(logits, 3.0)))
        self.assertEqual(self.oracle.baseline_max_absolute_logit_error, 0.0)

    def test_historical_context_is_explicitly_a_different_setup(self):
        self.assertIn("b0_full_modalities", HISTORICAL_B5["source_teacher_checkpoint"])
        self.assertIn("b4c_feature_compensation", HISTORICAL_B5["target_model_checkpoint"])
        self.assertEqual(HISTORICAL_B5["target_input"], "4 channels with T1c zeroed")


if __name__ == "__main__":
    unittest.main()
