import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from hierarchical_t1c_oracle import HierarchicalT1cOracle, SCALES
from oracle_fusion_ablations import _is_no_correction, experiment_configurations


class CountingProjection(nn.Module):
    def __init__(self, multiplier):
        super().__init__()
        self.multiplier = multiplier
        self.calls = 0

    def forward(self, value):
        self.calls += 1
        return self.multiplier * value


class TinyFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.mode = "region_enhanced"
        self.beta_region = 1.0
        self.logvar_min = -6.0
        self.logvar_max = 3.0
        self.alpha = nn.Parameter(torch.tensor(0.25))
        self.uncertainty_head = CountingProjection(0.0)
        self.region_head = CountingProjection(0.0)
        self.pseudo_projection = CountingProjection(2.0)


def _features(value=3.0):
    return {
        "deep": torch.full((1, 1, 1, 1, 1), value),
        "skip3": torch.full((1, 1, 1, 1, 1), value),
        "enc3": torch.full((1, 1, 1, 1, 1), value),
        **{
            scale: torch.full((1, 1, 1, 1, 1), value)
            for scale in SCALES
        },
    }


class OracleFusionConfigurationTests(unittest.TestCase):
    def test_configuration_grids_are_complete(self):
        self.assertEqual(len(experiment_configurations("O2")), 8)
        self.assertEqual(len(experiment_configurations("O3")), 12)
        self.assertEqual(len(experiment_configurations("O4")), 8)
        self.assertEqual(len(experiment_configurations("O5")), 33)

    def test_learned_alpha_is_not_misclassified_as_zero_correction(self):
        learned = experiment_configurations("O2")[0]
        self.assertIsNone(learned["alpha_values"])
        self.assertFalse(_is_no_correction(learned))
        self.assertTrue(_is_no_correction(experiment_configurations("O4")[0]))
        self.assertTrue(_is_no_correction(experiment_configurations("O5")[0]))

    def test_o4_scale_grid_matches_protocol(self):
        configurations = experiment_configurations("O4")
        self.assertEqual(
            [tuple(item["active_scales"]) for item in configurations],
            [(), ("24",), ("48",), ("96",), ("24", "48"),
             ("24", "96"), ("48", "96"), SCALES],
        )
        for item in configurations:
            self.assertEqual(item["reliability_mode"], "ones")
            self.assertEqual(item["region_mode"], "disabled")
            self.assertEqual(set(item["alpha_values"].values()), {0.05})

    def test_o5_has_zero_baseline_and_both_projection_modes(self):
        configurations = experiment_configurations("O5")
        self.assertEqual(configurations[0]["name"], "zero_alpha_baseline")
        self.assertEqual(set(configurations[0]["alpha_values"].values()), {0.0})
        self.assertEqual(
            {item["projection_mode"] for item in configurations[1:]},
            {"learned", "identity"},
        )


class OracleFusionPathTests(unittest.TestCase):
    def setUp(self):
        self.fusions = nn.ModuleDict({scale: TinyFusion() for scale in SCALES})
        completion = SimpleNamespace(latent_fusions=self.fusions)
        self.oracle = HierarchicalT1cOracle(None, completion, None)
        residual = {scale: torch.ones((1, 1, 1, 1, 1)) for scale in SCALES}
        self.oracle._teacher_residual = lambda student, t1c: (
            None, None, None, None, residual
        )
        self.paired = torch.zeros((1, 4, 1, 1, 1))

    @patch("hierarchical_t1c_oracle._decode", side_effect=lambda model, features: features)
    @patch("hierarchical_t1c_oracle._encode_all", side_effect=lambda model, value: _features())
    def test_disabled_gates_and_identity_projection_bypass_learned_modules(
        self, encode_all, _decode
    ):
        fused = self.oracle.hybrid_patch(
            self.paired,
            variant="clean_identity",
            alpha_values={scale: 0.1 for scale in SCALES},
            active_scales=("24",),
            reliability_mode="ones",
            region_mode="disabled",
            projection_mode="identity",
        )
        self.assertEqual(encode_all.call_args.args[1].shape[1], 3)
        self.assertTrue(torch.equal(fused["24"], torch.full_like(fused["24"], 3.1)))
        self.assertTrue(torch.equal(fused["48"], torch.full_like(fused["48"], 3.0)))
        self.assertTrue(torch.equal(fused["96"], torch.full_like(fused["96"], 3.0)))
        for fusion in self.fusions.values():
            self.assertEqual(fusion.uncertainty_head.calls, 0)
            self.assertEqual(fusion.region_head.calls, 0)
            self.assertEqual(fusion.pseudo_projection.calls, 0)
        stats = self.oracle.hybrid["clean_identity"]
        self.assertEqual(stats.value("raw_correction_ratio_48"), 0.0)
        self.assertEqual(stats.value("final_correction_ratio_48"), 0.0)

    @patch("hierarchical_t1c_oracle._decode", side_effect=lambda model, features: features)
    @patch("hierarchical_t1c_oracle._encode_all", side_effect=lambda model, value: _features())
    def test_default_path_retains_original_learned_formula(self, _encode_all, _decode):
        fused = self.oracle.hybrid_patch(
            self.paired,
            variant="default",
            alpha_values=None,
        )
        # uncertainty_head=0 => reliability=exp(-1); region_head=0 => A=.5;
        # projection doubles the unit residual; learned alpha=.25.
        expected_correction = 0.25 * torch.exp(torch.tensor(-1.0)) * 1.5 * 2.0
        self.assertTrue(torch.allclose(
            fused["24"], torch.full_like(fused["24"], 3.0 + expected_correction)
        ))
        for fusion in self.fusions.values():
            self.assertEqual(fusion.uncertainty_head.calls, 1)
            self.assertEqual(fusion.region_head.calls, 1)
            self.assertEqual(fusion.pseudo_projection.calls, 1)

    @patch(
        "hierarchical_t1c_oracle._decode",
        side_effect=lambda model, features: sum(features[scale] for scale in SCALES),
    )
    @patch("hierarchical_t1c_oracle._encode_all", side_effect=lambda model, value: _features())
    def test_zero_alpha_is_exact_identity(self, _encode_all, _decode):
        logits = self.oracle.hybrid_patch(
            self.paired,
            variant="zero",
            alpha_values={scale: 0.0 for scale in SCALES},
            reliability_mode="ones",
            region_mode="disabled",
            projection_mode="identity",
        )
        self.assertTrue(torch.equal(logits, torch.full_like(logits, 9.0)))
        self.assertEqual(self.oracle.zero_alpha_max_abs_error, 0.0)


if __name__ == "__main__":
    unittest.main()
