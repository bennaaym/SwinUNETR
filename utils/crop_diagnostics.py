"""Training-process diagnostics for the actual augmented BraTS crops."""

import csv
import json
import warnings
from collections import Counter
from pathlib import Path
from statistics import mean, median

import numpy as np

from utils.config import CROP_TISSUES


CONTENT = ("empty", "wt_only", "tc_without_et", "et_present")
COLORS = ("#141414", "#55a868", "#4c72b0", "#c44e52")


def crop_content(target, low_threshold):
    """Measure one [TC, WT, ET] target after augmentation."""
    tc, wt, et = (int(value) for value in (target > .5).flatten(1).sum(1).tolist())
    volume = target[0].numel()
    core, edema, background = tc - et, wt - tc, volume - wt
    content = "et_present" if et else "tc_without_et" if tc else "wt_only" if wt else "empty"
    return {
        "et_voxels": et, "non_enhancing_core_voxels": core, "edema_voxels": edema,
        "tc_voxels": tc, "wt_voxels": wt, "background_voxels": background,
        "total_voxels": volume, "tumor_occupancy": 100 * wt / volume,
        "number_of_classes": sum(count > 0 for count in (et, core, edema, background)),
        "content_category": content,
        "is_empty": wt == 0, "is_low_tumor": 0 < wt < low_threshold,
        "has_et": et > 0, "has_tc": tc > 0, "has_wt": wt > 0, "has_any_tumor": wt > 0,
        "has_edema": edema > 0, "has_non_enhancing_core": core > 0,
        "has_background": background > 0,
        "has_multiple_tumor_classes": sum(count > 0 for count in (et, core, edema)) >= 2,
    }


def _append(path, row):
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def _percentage(values):
    return 100 * mean(values) if values else 0.0


def summarize_crops(rows, probabilities):
    """Summarize one epoch. Percentages use all crops or all batches as labeled."""
    summary = {"epoch": rows[0]["epoch"], "total_crops": len(rows)}
    for key in ("is_empty", "is_low_tumor"):
        summary[key + "_count"] = sum(row[key] for row in rows)
        summary[key + "_pct"] = _percentage([row[key] for row in rows])
    for key in (
        "has_et", "has_tc", "has_wt", "has_edema", "has_non_enhancing_core",
        "has_background", "has_multiple_tumor_classes",
    ):
        summary[key + "_pct"] = _percentage([row[key] for row in rows])
    for tissue in ("wt", "et", "tc"):
        counts = [row[tissue + "_voxels"] for row in rows]
        summary[tissue + "_voxels_mean"] = mean(counts)
        summary[tissue + "_voxels_median"] = median(counts)
    for content in CONTENT:
        summary[content + "_pct"] = _percentage([row["content_category"] == content for row in rows])
    for tissue in CROP_TISSUES:
        summary["configured_" + tissue + "_pct"] = 100 * probabilities.get(tissue, 0)
        summary["requested_" + tissue + "_pct"] = _percentage(
            [row["requested_category"] == tissue for row in rows]
        )
        summary["realized_" + tissue + "_pct"] = _percentage(
            [row["actual_center_category"] == tissue for row in rows]
        )
    summary["fallback_pct"] = _percentage([row["fallback_used"] for row in rows])
    summary["fallback_reasons"] = json.dumps(
        Counter(row["fallback_reason"] for row in rows if row["fallback_used"]), sort_keys=True
    )
    for empty, key in ((True, "empty_seg_loss_mean"), (False, "nonempty_seg_loss_mean")):
        losses = [row["seg_loss"] for row in rows if row["is_empty"] == empty]
        summary[key] = mean(losses) if losses else None
    # The diagnostic train path enforces batch size 1.
    summary["high_seg_loss_batch_pct"] = _percentage([row["seg_loss"] >= .99 for row in rows])
    for key in (
        "valid_prototype_examples", "valid_tumor_prototype_examples", "valid_supcon_anchors",
        "valid_positive_pairs", "valid_negative_pairs",
    ):
        summary[key + "_batch_pct"] = _percentage([row[key] > 0 for row in rows])
    return summary


class CropDiagnostics:
    def __init__(self, logdir, options, sampling, epoch, val_every, contrastive):
        self.directory = Path(logdir) / "diagnostics" / "crop_sampling"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.options = options
        self.probabilities = {}
        if sampling.get("enabled"):
            self.probabilities = sampling.get("probabilities") or {
                "et": sampling["et_ratio"], "non_enhancing_core": sampling["tc_non_et_ratio"],
                "background": sampling["background_ratio"],
            }
        self.epoch = epoch
        self.contrastive = contrastive
        self.examples_due = options["save_examples"] and (epoch == 0 or (epoch + 1) % val_every == 0)
        self.examples = Counter()
        self.rows = []

    def record(self, batch_index, batch, target, image, seg_loss, prototype_loss, supcon_loss,
               pairs, prototype_examples, tumor_prototype_examples, extra=None):
        def metadata(key, default=""):
            return batch[key][0] if key in batch else default

        def coordinate(key):
            value = metadata(key, None)
            return json.dumps(value.tolist()) if value is not None else ""

        requested = metadata("crop_requested_category", "uniform")
        actual = metadata("crop_category", "uniform")
        reason = metadata("crop_fallback_transition", "none")
        row = {
            "epoch": self.epoch, "batch": batch_index,
            "patient_id": Path(metadata("patient")).name, "timepoint": Path(metadata("timepoint")).name,
            "requested_category": self._canonical(requested),
            "actual_center_category": self._canonical(actual),
            "fallback_used": reason != "none", "fallback_reason": reason,
            "selected_voxel_pre_augmentation": coordinate("crop_selected_voxel"),
            "selected_voxel_in_roi_pre_augmentation": coordinate("crop_selected_voxel_in_roi"),
            **{f"probability_{tissue}": self.probabilities.get(tissue, 0) for tissue in CROP_TISSUES},
            **crop_content(target, self.options["low_tumor_wt_voxels"]),
            "seg_loss": seg_loss, "prototype_loss": prototype_loss, "supcon_loss": supcon_loss,
            "valid_supcon_anchors": pairs.get("valid_anchors", 0),
            "valid_positive_pairs": pairs.get("valid_positive_pairs", 0),
            "valid_negative_pairs": pairs.get("valid_negative_pairs", 0),
            "valid_prototype_examples": prototype_examples,
            "valid_tumor_prototype_examples": tumor_prototype_examples,
            **(extra or {}),
        }
        self.rows.append(row)
        _append(self.directory / "crop_statistics.csv", row)
        if self.examples_due:
            categories = [row["actual_center_category"]]
            categories += [name for name, flag in (("empty", "is_empty"), ("low_tumor", "is_low_tumor"))
                           if row[flag]]
            for category in categories:
                if self.examples[category] < self.options["max_examples_per_category"]:
                    self._example(category, row, image, target)
                    self.examples[category] += 1

    @staticmethod
    def _canonical(category):
        return "non_enhancing_core" if category == "tc_non_et" else category

    def finish(self, writer=None):
        if not self.rows:
            return None
        summary = summarize_crops(self.rows, self.probabilities)
        if "et_core_negative_pairs" in self.rows[0]:
            summary["et_core_valid_pair_batch_pct"] = _percentage(
                [r["et_core_negative_pairs"] > 0 for r in self.rows]
            )
            summary["eligible_et_core_crop_pct"] = _percentage([
                r["eligible_enhancing_tumor"] > 0 and r["eligible_non_enhancing_core"] > 0 for r in self.rows
            ])
            for key in ("selected_outside_support", "selected_outside_acquired_fov",
                        "selected_pre_intensity_zero", "et_core_negative_pairs"):
                summary[key] = sum(r[key] for r in self.rows)
            summary["image_support_fraction_mean"] = mean(r["image_support_fraction"] for r in self.rows)
        path = self.directory / "epoch_summary.csv"
        _append(path, summary)
        if writer is not None:
            for key, value in summary.items():
                if key != "epoch" and isinstance(value, (float, int)):
                    writer.add_scalar("crop_sampling/" + key, value, self.epoch)
        self._warn(summary)
        if (self.epoch + 1) % self.options["plot_every_epochs"] == 0:
            with path.open(newline="", encoding="utf-8") as stream:
                self._plots(summary, list(csv.DictReader(stream)))
        return summary

    def _warn(self, summary):
        for key, threshold, upper in (
            ("is_empty_pct", "warn_empty_fraction", True),
            ("is_low_tumor_pct", "warn_low_tumor_fraction", True),
            ("has_et_pct", "warn_min_et_fraction", False),
            ("has_non_enhancing_core_pct", "warn_min_core_fraction", False),
            ("valid_supcon_anchors_batch_pct", "warn_min_supcon_fraction", False),
        ):
            if key.startswith("valid_supcon") and not self.contrastive:
                continue
            limit = 100 * self.options[threshold]
            value = summary[key]
            if (value > limit if upper else value < limit):
                warnings.warn(f"Crop sampling epoch {self.epoch}: {key}={value:.1f}%, threshold={limit:.1f}%")
        for tissue in self.probabilities:
            realized = summary[f"realized_{tissue}_pct"]
            for source in ("configured", "requested"):
                gap = abs(summary[f"{source}_{tissue}_pct"] - realized)
                if gap > 100 * self.options["warn_center_deviation"]:
                    warnings.warn(
                        f"Crop sampling epoch {self.epoch}: {tissue} {source}/realized gap {gap:.1f} pp"
                    )

    def _plots(self, row, history):
        from matplotlib.figure import Figure

        plot_dir = self.directory / "plots" / f"epoch_{self.epoch:04d}"
        plot_dir.mkdir(parents=True, exist_ok=True)

        def draw(name, title, draw_axes, ylabel="Percent"):
            fig = Figure(figsize=(8, 4), layout="constrained")
            ax = fig.subplots()
            draw_axes(ax)
            ax.set(title=title, ylabel=ylabel)
            fig.savefig(plot_dir / (name + ".png"), dpi=120)

        draw("crop_content", "Crop content", lambda ax: ax.bar(
            ["No tumor", "WT only", "TC without ET", "ET present"], [row[k + "_pct"] for k in CONTENT]
        ))
        draw("tissue_presence", "Tissues present in training crops", lambda ax: ax.bar(
            ["ET", "Non-enhancing core", "Edema", "Background"],
            [row["has_" + k + "_pct"] for k in CROP_TISSUES],
        ))
        occupancy = [crop["tumor_occupancy"] for crop in self.rows]
        draw("occupancy", "Tumor occupancy (%)", lambda ax: ax.hist(occupancy, bins=25), "Crops")
        draw("loss_vs_occupancy", "Segmentation loss vs. tumor occupancy (%)", lambda ax: ax.scatter(
            occupancy, [crop["seg_loss"] for crop in self.rows], s=9, alpha=.5
        ), "Segmentation loss")

        def centers(ax):
            x = np.arange(len(CROP_TISSUES) + 1)
            for offset, prefix, label in ((-.24, "configured", "Configured"), (0, "requested", "Requested"),
                                          (.24, "realized", "Realized / fallback")):
                values = [row[f"{prefix}_{name}_pct"] for name in CROP_TISSUES]
                ax.bar(x + offset, values + [row["fallback_pct"] if prefix == "realized" else 0],
                       width=.24, label=label)
            ax.set_xticks(x, ["ET", "Non-enhancing core", "Edema", "Background", "Fallback"])
            ax.legend()

        def trends(ax, fields):
            for field, label in fields:
                ax.plot([int(r["epoch"]) for r in history], [float(r[field]) for r in history],
                        marker=".", label=label)
            ax.set_xlabel("Epoch")
            ax.legend()

        draw("centers", "Requested and realized crop centers", centers)
        draw("empty_low_tumor", "Empty and low-tumor crop rates", lambda ax: trends(ax, (
            ("is_empty_pct", "Empty"), ("is_low_tumor_pct", "Low tumor"),
        )))
        draw("contrastive_availability", "Batches with contrastive supervision", lambda ax: trends(ax, (
            ("valid_supcon_anchors_batch_pct", "SupCon anchors"),
            ("valid_positive_pairs_batch_pct", "Positive pairs"),
            ("valid_negative_pairs_batch_pct", "Negative pairs"),
            ("valid_tumor_prototype_examples_batch_pct", "Tumor prototype examples"),
        )))

    def _example(self, category, row, image, target):
        from matplotlib.colors import ListedColormap
        from matplotlib.figure import Figure

        directory = self.directory / "examples" / f"epoch_{self.epoch:04d}"
        directory.mkdir(parents=True, exist_ok=True)
        t2f = image[2].detach().float().cpu().numpy()
        tc, wt, et = (target > .5).detach().cpu().numpy()
        tissues = wt.astype(np.uint8)
        tissues[tc] = 2
        tissues[et] = 3
        fig = Figure(figsize=(8, 9), layout="constrained")
        axes = fig.subplots(3, 2)
        for axis, view in enumerate(("Sagittal", "Coronal", "Axial")):
            counts = wt.sum(axis=tuple(dim for dim in range(3) if dim != axis))
            index = int(counts.argmax()) if wt.any() else len(counts) // 2
            for ax, volume, color, label in (
                (axes[axis, 0], t2f, "gray", "T2f"),
                (axes[axis, 1], tissues, ListedColormap(COLORS), "Ground truth"),
            ):
                ax.imshow(np.take(volume, index, axis=axis).T, cmap=color, origin="lower",
                          **({"vmin": 0, "vmax": 3} if label == "Ground truth" else {}))
                ax.set_title(f"{view} {index} · {label}")
                ax.axis("off")
        fig.suptitle(
            f"{row['patient_id']} {row['timepoint']} · {row['requested_category']} → {row['actual_center_category']}\n"
            f"ET/TC/WT {row['et_voxels']}/{row['tc_voxels']}/{row['wt_voxels']} voxels · "
            f"{row['tumor_occupancy']:.3f}% tumor · loss {row['seg_loss']:.4f}\n"
            f"Valid SupCon pairs: {'yes' if row['valid_supcon_anchors'] else 'no'}"
        )
        fig.savefig(directory / f"{category}_batch_{row['batch']:05d}.png", dpi=120)
