"""Replay the archived C4 crop manifest against the corrected auxiliary path."""

import argparse
import csv
import hashlib
import sys
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from monai.losses import DiceLoss

from c4 import OnlineHardMiner, SampledSupConLoss, exclusive_tissue_labels, gather_spatial
from models import build_model
from utils.c4_support import SUPPORT_KEY, feature_support
from utils.checkpoint import load_model_weights
from utils.data_utils import get_loader


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("runs/c4_preflight_diagnostics"))
    parser.add_argument("--output", type=Path, required=True)
    cli = parser.parse_args()
    # Reuse the archived read-only instrumentation, including its mining trace.
    sys.path.insert(0, str(cli.archive.resolve()))
    from audit_c4_preflight import (
        CHECKPOINTS, PAIR_CLASSES, TISSUES, args_from_run, boundary_distance, gradients,
        observe_mining, pair_masks, seed, write_rows,
    )

    cli.output.mkdir(parents=True, exist_ok=False)
    seed(705)
    args = args_from_run()
    model = build_model(args, use_checkpoint=False).train()
    checkpoint = load_model_weights(str(CHECKPOINTS[9]), model, fold=2)
    assert checkpoint["epoch"] == 9
    del checkpoint
    args.contrastive = {**args.contrastive, "image_support": "pre_intensity_bbox"}
    train, _ = get_loader(args)
    with (cli.archive / "fixed_crops.csv").open(newline="") as file:
        manifest = list(csv.DictReader(file))
    balanced = SampledSupConLoss(class_balanced_anchors=True)
    policies = {
        "original_corrected_mask": (OnlineHardMiner(), model.supcon_loss, True),
        "balanced_before": (OnlineHardMiner(et_core_hard_fraction=.5), balanced, False),
        "balanced_mask_only": (OnlineHardMiner(et_core_hard_fraction=.5), balanced, True),
        "balanced_corrected": (OnlineHardMiner(et_core_hard_fraction=.5, fair_random_allocation=True), balanced, True),
    }
    dice = DiceLoss(sigmoid=True, squared_pred=args.squared_dice,
                    smooth_nr=args.smooth_nr, smooth_dr=args.smooth_dr)
    e2 = tuple(model.encoder2.parameters())
    inputs = (*e2, model.swinViT.patch_embed.proj.weight, model.prototype_loss.prototypes)
    groups = {"encoder2": range(len(e2)), "patch_projection": [len(e2)]}
    rows, pair_rows, gradient_rows, examples = [], [], [], []
    for i, batch in enumerate(islice(train, 32)):
        image, target = batch["image"].as_tensor(), batch["label"].as_tensor()
        assert digest(image) == manifest[i]["input_sha256"], f"Training image changed for crop {i}"
        assert digest(target) == manifest[i]["label_sha256"], f"Training target changed for crop {i}"
        output = model(image, return_c4=True)
        size = output["feature"].shape[2:]
        support, fov, signal = feature_support(batch[SUPPORT_KEY], size, image.device)
        labels, tissue_valid = exclusive_tissue_labels(target, size, exclude_ambiguous_boundaries=True)
        old_mask = F.interpolate(image.abs().sum(1, keepdim=True).gt(0).float(), size=size, mode="nearest").bool()[:, 0]
        labels = labels.flatten()
        distances = np.zeros(len(labels))
        for cls in range(4):
            mask = (labels == cls).reshape(size).numpy()
            distances[mask.flatten()] = boundary_distance(mask)[mask]
        support_dist = boundary_distance(support[0].numpy()).flatten()
        logits = F.interpolate(output["logits"].detach(), size=size, mode="trilinear", align_corners=False)
        spacing = tuple(n // m for n, m in zip(target.shape[2:], size))
        for policy, (miner, criterion, corrected) in policies.items():
            eligible = tissue_valid & (support if corrected else old_mask)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(705000 + i)
                selected, trace = observe_mining(miner, labels.reshape(1, *size), eligible,
                                                 output["supcon_embedding"], logits)
            assert len(selected) == len(selected.unique()) <= 1024
            assert eligible.flatten()[selected].all()
            if corrected:
                assert support.flatten()[selected].all() and fov.flatten()[selected].all()
            y = labels[selected]
            zp = gather_spatial(output["prototype_embedding"], selected)
            zs = gather_spatial(output["supcon_embedding"], selected)
            pl, dl, _, subgroup = model.prototype_loss(zp, y)
            sl, stats = criterion(zs, y, subgroup)
            pos, neg, anchors = pair_masks(y, subgroup, criterion.prototype_aware_positives)
            assert int(neg.sum()) == stats["valid_negative_pairs"] and int(pos.sum()) == stats["valid_positive_pairs"]
            prefix = {"crop": i, "policy": policy}
            reserved = trace.get("focused_budget", 0)
            focused, hard = len(trace.get("focused", ())), len(trace.get("hard", ()))
            row = {
                **prefix, "selected": len(y), "duplicates": len(y) - len(selected.unique()),
                "support_fraction": float(support.float().mean()),
                "outside_support": int((~support.flatten()[selected]).sum()),
                "outside_acquired_fov": int((~fov.flatten()[selected]).sum()),
                "zero_before_intensity": int((~signal.flatten()[selected]).sum()),
                "supported_zero_before_intensity": int((support.flatten()[selected] & ~signal.flatten()[selected]).sum()),
                "zero_signal_tumor": int(((y != 0) & ~signal.flatten()[selected]).sum()),
                "random": len(y) - focused - hard, "general": hard, "focused": focused,
                "reserved": reserved, "redistributed": reserved - focused,
                "focused_et": int((labels[trace["focused"]] == 3).sum()) if focused else 0,
                "focused_core": int((labels[trace["focused"]] == 2).sum()) if focused else 0,
                **{f"{kind}_{name}": count for kind, values in (
                    ("eligible", labels[eligible.flatten()]), ("selected", y), ("anchor", y[anchors]),
                    ("prototype", y),
                ) for name, count in zip(TISSUES, torch.bincount(values, minlength=4).tolist())},
                **{key: stats[key] for key in ("valid_anchors", "valid_positive_pairs", "valid_negative_pairs")},
            }
            z = F.normalize(zs.detach().float(), dim=1)
            cosine = z @ z.T
            for a in range(4):
                for b in range(4):
                    mask = (y[:, None] == a) & (y == b)
                    row[f"positive_{TISSUES[a]}_{TISSUES[b]}"] = int((pos & mask).sum())
                    row[f"negative_{TISSUES[a]}_{TISSUES[b]}"] = int((neg & mask).sum())
            for name, classes in PAIR_CLASSES.items():
                pair = torch.zeros_like(neg)
                for a, b in classes:
                    pair |= ((y[:, None] == a) & (y == b)) | ((y[:, None] == b) & (y == a))
                contributing = pair & neg
                values = cosine[contributing].numpy()
                extreme = contributing & (cosine > .99)
                used = extreme.any(0) | extreme.any(1)
                endpoints = selected[used].numpy()
                quantiles = np.quantile(values, [.5, .9, .95, .99]) if len(values) else [None] * 4
                pair_rows.append({
                    **prefix, "pair": name, "count": len(values),
                    **dict(zip(("p50", "p90", "p95", "p99"), quantiles)),
                    "gt_095": int((values > .95).sum()), "gt_099": int((values > .99).sum()),
                    "unique_extreme_endpoints": len(endpoints),
                    "extreme_median_tissue_distance": np.median(distances[endpoints]) if len(endpoints) else None,
                    "extreme_median_support_distance": np.median(support_dist[endpoints]) if len(endpoints) else None,
                })
                if policy == "balanced_corrected" and name == "et_core" and extreme.any():
                    j, k = np.unravel_index(int(cosine.masked_fill(~extreme, -torch.inf).argmax()), cosine.shape)
                    coords = [tuple(int(v * s) for v, s in zip(np.unravel_index(int(selected[t]), size), spacing))
                              for t in (j, k)]
                    examples.append((float(cosine[j, k]), i, coords, [int(y[j]), int(y[k])],
                                     image[0, 2].clone(), target[0].clone()))
            rows.append(row)
            if policy in ("balanced_before", "balanced_corrected"):
                terms = {"dice": dice(output["logits"], target), "prototype": .05 * pl,
                         "supcon": .05 * sl, "diversity": .001 * dl}
                measurements, _ = gradients(terms, inputs, groups)
                assert all(torch.isfinite(terms[key]).item() for key in terms)
                gradient_rows.extend({**prefix, "layer": name, **values} for name, values in measurements.items())
        print(f"Verified the archived crop {i + 1}/32", flush=True)
    assert len(rows) == 128 and all(p.grad is None for p in model.parameters())
    write_rows(cli.output / "sampling.csv", rows)
    write_rows(cli.output / "pair_quantiles.csv", pair_rows)
    write_rows(cli.output / "gradient_comparison.csv", gradient_rows)
    from matplotlib.figure import Figure
    from matplotlib.colors import ListedColormap
    example_rows = []
    for score, index, coords, tissues, image, target in sorted(examples, key=lambda x: -x[0])[:4]:
        fig = Figure(figsize=(8, 6), layout="constrained")
        axes = fig.subplots(2, 2)
        tissue_map = target.long().sum(0)
        for line, (x, y, z) in enumerate(coords):
            axes[line, 0].imshow(image[:, :, z].T, cmap="gray", origin="lower")
            axes[line, 1].imshow(tissue_map[:, :, z].T, cmap=ListedColormap(["#333333", "#55a868", "#4c72b0", "#c44e52"]),
                                 origin="lower", vmin=0, vmax=3)
            for ax, title in zip(axes[line], ("T2f", "Tissue labels")):
                ax.scatter(x, y, marker="+", color="yellow", s=95, linewidth=1.5)
                ax.set_title(f"{title} · {TISSUES[tissues[line]]} at ({x}, {y}, {z})")
                ax.axis("off")
        fig.suptitle(f"Crop {index} · ET–core contributing negative · cosine {score:.5f}")
        file = f"et_core_crop_{index:02d}.png"
        fig.savefig(cli.output / file, dpi=140)
        example_rows.append({"crop": index, "cosine": score, "first_native_xyz": coords[0],
                             "second_native_xyz": coords[1], "figure": file})
    write_rows(cli.output / "visual_examples.csv", example_rows)


if __name__ == "__main__":
    main()
