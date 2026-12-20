"""Synthetic CPU-only checks; never load BraTS scans or checkpoints."""
import numpy as np
import torch

from diagnose_experiments import case_comparisons, feature_scores, group_for_key, parameter_drift, select_overlays
from shared_evaluation import scan_metrics


def test_parameter_group_drift():
    reference = {
        "swinViT.patch.weight": torch.tensor([1., 2.]),
        "decoder1.weight": torch.tensor([2., 2.]),
        "out.conv.weight": torch.tensor([1.]),
    }
    candidate = {
        "swinViT.patch.weight": torch.tensor([2., 2.]),
        "decoder1.weight": torch.tensor([2., 3.]),
        "out.conv.weight": torch.tensor([1.]),
    }
    result = parameter_drift(reference, candidate)
    assert result["encoder"]["relative_l2"] > 0
    assert result["decoder"]["relative_l2"] > 0
    assert result["segmentation_head"]["relative_l2"] == 0
    assert group_for_key("encoder2.layer.weight") == "encoder"
    try:
        group_for_key("unknown.weight")
    except ValueError:
        pass
    else:
        raise AssertionError("Unknown group must fail")


def test_feature_separation_detects_toy_clusters():
    embeddings = torch.tensor([[1., 0.], [.99, .01], [-1., 0.], [-.99, -.01]])
    result = feature_scores(embeddings, [0, 0, 1, 1])
    assert result["within_cosine"] > .9
    assert result["between_cosine"] < -.9
    assert result["separation_margin"] > 1.8
    assert result["nearest_neighbor_accuracy"] == 1


def test_paired_scan_selection():
    truth = torch.zeros(3, 2, 2, 2, dtype=torch.bool)
    truth[:, 0, 0, 0] = True
    good = scan_metrics(truth, truth, "case-good")
    empty = scan_metrics(torch.zeros_like(truth), truth, "case-good")
    rows = {"specialist": [empty], "E2": [good], "E3": [empty], "E5": [good]}
    paired = case_comparisons(rows)
    assert any(r["experiment"] == "E2" and r["region"] == "ET" and r["delta_dice"] == 1 for r in paired)
    chosen = select_overlays(paired)
    assert chosen and chosen[0]["case_id"] == "case-good"
