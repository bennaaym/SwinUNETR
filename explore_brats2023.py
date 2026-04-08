"""
explore_brats2023.py  —  BraTS 2023 GLI  (Pre-treatment Glioma)

What this script does:
  1. Scans dataset structure and prints a summary
  2. Checks label values and their distributions
  3. Reports volume dimensions and voxel spacing
  4. Reports per-modality intensity statistics
  5. Saves a visualisation PNG for sample cases
  6. Generates a 5-fold JSON file compatible with the SwinUNETR training pipeline

Confirmed dataset facts (from direct inspection):
  - 1,251 cases,  IDs: BraTS-GLI-XXXXX-000  (-000 = pre-treatment baseline)
  - Volume shape : 240 x 240 x 155,  1 mm isotropic
  - Labels       : {0, 1, 2, 3}  (all cases have all labels)
      0 = Background
      1 = NCR  – Necrotic Tumor Core
      2 = ED   – Peritumoral Edema
      3 = ET   – Enhancing Tumor   <-- was label 4 in BraTS2021 !
  - Modalities   : t1n  t1c  t2w  t2f  (stored in that channel order)

Training channel mapping (3 output channels):
  TC (Tumor Core)  = label 1 | label 3
  WT (Whole Tumor) = label 1 | label 2 | label 3
  ET (Enhancing)   = label 3

Run:
  python explore_brats2023.py --data_dir ./data/BraTS2023-BraTS-GLI-TrainingData
"""

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

# ── dataset constants ──────────────────────────────────────────────────────────

MODALITIES = ["t1n", "t1c", "t2w", "t2f"]
MOD_NAMES  = {"t1n": "T1 native", "t1c": "T1 contrast (Gd)",
               "t2w": "T2 weighted", "t2f": "T2 FLAIR"}

LABEL_INFO = {
    0: ("Background",           "black",  None),
    1: ("NCR – Necrotic Core",  "red",    "mask NCR region (hypo-intense on T1c)"),
    2: ("ED  – Edema",          "green",  "bright on T2/FLAIR, not on T1c"),
    3: ("ET  – Enhancing",      "yellow", "hyper-intense on T1c (Gd crosses BBB)"),
}
EXPECTED_LABELS = {0, 1, 2, 3}

# 3-channel mapping for training  (correct for BraTS 2023)
CHANNELS = {
    "TC": lambda l: np.isin(l, [1, 3]),
    "WT": lambda l: np.isin(l, [1, 2, 3]),
    "ET": lambda l: l == 3,
}

# what the original BraTS2021 transform does  (WRONG for 2023)
LEGACY_CHANNELS = {
    "TC": lambda l: np.isin(l, [1, 4]),
    "WT": lambda l: np.isin(l, [1, 2, 4]),
    "ET": lambda l: l == 4,
}

# ── helpers ────────────────────────────────────────────────────────────────────

def hdr(title: str):
    print(f"\n{'═'*64}")
    print(f"  {title}")
    print(f"{'═'*64}")


def discover_cases(root: Path) -> list[Path]:
    return sorted([p for p in root.iterdir() if p.is_dir()])


def load_vol(path: Path) -> tuple[np.ndarray, object]:
    img = nib.load(str(path))
    return np.asarray(img.dataobj), img.header


def nonzero_stats(arr: np.ndarray) -> dict:
    v = arr[arr != 0].astype(np.float32)
    if v.size == 0:
        return dict(mean=0.0, std=0.0, p1=0.0, p99=0.0, min=0.0, max=0.0)
    return dict(
        mean=float(v.mean()), std=float(v.std()),
        p1=float(np.percentile(v, 1)), p99=float(np.percentile(v, 99)),
        min=float(v.min()), max=float(v.max()),
    )

# ── sections ───────────────────────────────────────────────────────────────────

def section_structure(root: Path, cases: list[Path]):
    hdr("1 · DATASET STRUCTURE")
    print(f"  Root  : {root}")
    print(f"  Cases : {len(cases)}")
    if not cases:
        return
    sample = cases[0]
    print(f"\n  Example case folder → {sample.name}/")
    for f in sorted(sample.iterdir()):
        print(f"    {f.name}")
    # ID pattern
    suffixes = Counter(c.name.split("-")[-1] for c in cases)
    print(f"\n  Timepoint suffixes : {dict(suffixes)}")
    if set(suffixes.keys()) <= {"000", "001"}:
        print("  Pre-treatment scans only (-000 baseline, -001 second baseline).")
    else:
        print("  ⚠️  Unexpected timepoint suffixes — verify dataset.")


def section_dimensions(cases: list[Path], n: int):
    hdr(f"2 · VOLUME DIMENSIONS & SPACING  (first {n} cases)")
    shapes, spacings = [], []
    for c in cases[:n]:
        p = c / f"{c.name}-seg.nii.gz"
        if p.exists():
            img = nib.load(str(p))
            shapes.append(img.shape)
            spacings.append(tuple(float(x) for x in img.header.get_zooms()[:3]))
    if not shapes:
        print("  No files found.")
        return
    print(f"  Unique shapes  : {set(shapes)}")
    sp = np.array(spacings)
    print(f"  Spacing (mm)   : mean={sp.mean(0).round(3)}  "
          f"min={sp.min(0).round(3)}  max={sp.max(0).round(3)}")
    print(f"\n  ROI guidance for training:")
    print(f"    Shape 240×240×155 → roi_x=roi_y=roi_z=96 is standard.")
    print(f"    CropForeground will shrink each volume to the brain mask first.")


def section_labels(cases: list[Path], n: int):
    hdr(f"3 · LABEL ANALYSIS  (first {n} cases)")

    total_vox   = 0
    lbl_vox     = defaultdict(int)
    lbl_cases   = defaultdict(int)
    ch_correct  = defaultdict(int)
    ch_legacy   = defaultdict(int)

    for c in cases[:n]:
        p = c / f"{c.name}-seg.nii.gz"
        if not p.exists():
            continue
        seg, _ = load_vol(p)
        total_vox += seg.size
        present = set(int(v) for v in np.unique(seg))
        for lbl in present:
            lbl_vox[lbl]   += int(np.sum(seg == lbl))
            lbl_cases[lbl] += 1
        for ch, fn in CHANNELS.items():
            ch_correct[ch] += int(fn(seg).sum())
        for ch, fn in LEGACY_CHANNELS.items():
            ch_legacy[ch] += int(fn(seg).sum())

    found = sorted(lbl_vox)
    unexpected = set(found) - EXPECTED_LABELS
    print(f"  Labels found    : {found}")
    if unexpected:
        print(f"  ⚠️  Unexpected  : {unexpected}")
    else:
        print(f"  ✅  Matches expected BraTS2023 set {{0,1,2,3}}")

    print(f"\n  {'Lbl':>4}  {'Voxels':>14}  {'% total':>9}  "
          f"{'# cases':>8}  Meaning  |  MRI appearance")
    print(f"  {'─'*4}  {'─'*14}  {'─'*9}  {'─'*8}  {'─'*55}")
    for lbl in found:
        pct  = 100.0 * lbl_vox[lbl] / total_vox if total_vox else 0.0
        info = LABEL_INFO.get(lbl, ("Unknown", "", ""))
        name, _, note = info
        print(f"  {lbl:>4}  {lbl_vox[lbl]:>14,}  {pct:>8.4f}%  "
              f"{lbl_cases[lbl]:>8}  {name:25s}  {note or ''}")

    print(f"\n  Training channel foreground voxels — CORRECT mapping ✅")
    print(f"  {'Channel':6}  {'Voxels':>14}  Definition")
    print(f"  {'─'*6}  {'─'*14}  {'─'*30}")
    defs = {"TC": "label 1 | label 3", "WT": "label 1 | 2 | 3", "ET": "label 3"}
    for ch, vox in ch_correct.items():
        flag = "  ⚠️ zero!" if vox == 0 else ""
        print(f"  {ch:6}  {vox:>14,}  {defs[ch]}{flag}")

    print(f"\n  Training channel foreground voxels — WRONG legacy BraTS2021 mapping ❌")
    print(f"  {'Channel':6}  {'Voxels':>14}  Note")
    print(f"  {'─'*6}  {'─'*14}  {'─'*45}")
    for ch, vox in ch_legacy.items():
        note = "uses label 4 — absent in BraTS2023!" if vox == 0 else ""
        print(f"  {ch:6}  {vox:>14,}  {note}")


def section_intensity(cases: list[Path], n: int):
    hdr(f"4 · INTENSITY STATISTICS  (first {n} cases, non-zero voxels)")
    agg = {m: [] for m in MODALITIES}
    for c in cases[:n]:
        for mod in MODALITIES:
            p = c / f"{c.name}-{mod}.nii.gz"
            if p.exists():
                arr, _ = load_vol(p)
                agg[mod].append(nonzero_stats(arr))

    print(f"\n  {'Mod':5}  {'mean':>9}  {'std':>9}  {'p1':>9}  {'p99':>9}  "
          f"{'min':>9}  {'max':>9}  n")
    print(f"  {'─'*5}  {'─'*9}  {'─'*9}  {'─'*9}  {'─'*9}  {'─'*9}  {'─'*9}  ──")
    for mod in MODALITIES:
        s = agg[mod]
        if not s:
            print(f"  {mod:5}  (no files)")
            continue
        def avg(key): return np.mean([x[key] for x in s])
        print(f"  {mod:5}  {avg('mean'):>9.1f}  {avg('std'):>9.1f}  "
              f"{avg('p1'):>9.1f}  {avg('p99'):>9.1f}  "
              f"{avg('min'):>9.1f}  {avg('max'):>9.1f}  {len(s)}")
    print(f"\n  NormalizeIntensityd(nonzero=True, channel_wise=True) is correct here.")
    print(f"  No ScaleIntensityRanged is needed (MRI has no fixed HU scale).")


def section_visualise(cases: list[Path], n: int, out_dir: Path):
    hdr(f"5 · VISUALISATION  (saving {n} PNGs to {out_dir})")
    out_dir.mkdir(parents=True, exist_ok=True)

    seg_colours = {0: [0,0,0], 1: [1,0,0], 2: [0,1,0], 3: [1,1,0]}

    def seg_rgb(seg2d):
        rgb = np.zeros((*seg2d.shape, 3), dtype=float)
        for lbl, col in seg_colours.items():
            m = seg2d == lbl
            for c in range(3): rgb[m, c] = col[c]
        return rgb

    for case in cases[:n]:
        stem = case.name
        vols = {}
        for mod in MODALITIES:
            p = case / f"{stem}-{mod}.nii.gz"
            vols[mod] = load_vol(p)[0] if p.exists() else None
        seg_p = case / f"{stem}-seg.nii.gz"
        if not seg_p.exists():
            continue
        seg, _ = load_vol(seg_p)

        # pick axial slice with most tumor
        z = int((seg > 0).sum(axis=(0, 1)).argmax())

        fig, axes = plt.subplots(1, 5, figsize=(22, 4))
        fig.suptitle(f"BraTS2023-GLI  |  {stem}  |  axial z={z}", fontsize=10)

        for ax, mod in zip(axes[:4], MODALITIES):
            v = vols.get(mod)
            if v is not None:
                sl = v[:, :, z].T
                vmax = float(np.percentile(sl[sl > 0], 99)) if (sl > 0).any() else 1.0
                ax.imshow(sl, cmap="gray", vmin=0, vmax=vmax, origin="lower")
            ax.set_title(MOD_NAMES[mod], fontsize=8)
            ax.axis("off")

        ax = axes[4]
        bg = vols.get("t1c")
        if bg is not None:
            sl = bg[:, :, z].T
            vmax = float(np.percentile(sl[sl > 0], 99)) if (sl > 0).any() else 1.0
            ax.imshow(sl, cmap="gray", vmin=0, vmax=vmax, origin="lower")
        seg2d = seg[:, :, z].T
        ax.imshow(seg_rgb(seg2d), alpha=(seg2d > 0).astype(float) * 0.7, origin="lower")
        patches = [mpatches.Patch(color=LABEL_INFO[l][1], label=f"{l}: {LABEL_INFO[l][0]}")
                   for l in [1, 2, 3] if np.any(seg == l)]
        ax.legend(handles=patches, loc="lower right", fontsize=6)
        ax.set_title("Segmentation on T1c", fontsize=8)
        ax.axis("off")

        out = out_dir / f"{stem}.png"
        plt.tight_layout()
        plt.savefig(str(out), dpi=120, bbox_inches="tight")
        plt.close()
        print(f"  Saved {out.name}")


def section_generate_json(cases: list[Path], out_path: Path, n_folds: int, seed: int):
    hdr(f"6 · JSON GENERATION  → {out_path}  ({n_folds} folds, seed={seed})")

    # All BraTS2023 cases are independent patients (one timepoint per patient)
    indices = list(range(len(cases)))
    random.seed(seed)
    random.shuffle(indices)

    entries = []
    for rank, idx in enumerate(indices):
        c    = cases[idx]
        stem = c.name
        fold = rank % n_folds
        entry = {
            "image": [
                f"{stem}/{stem}-t1n.nii.gz",
                f"{stem}/{stem}-t1c.nii.gz",
                f"{stem}/{stem}-t2w.nii.gz",
                f"{stem}/{stem}-t2f.nii.gz",
            ],
            "label": f"{stem}/{stem}-seg.nii.gz",
            "fold":  fold,
        }
        entries.append(entry)

    payload = {"training": entries}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    fold_counts = Counter(e["fold"] for e in entries)
    print(f"  Total cases : {len(entries)}")
    for fi in range(n_folds):
        val_n  = fold_counts[fi]
        train_n = len(entries) - val_n
        print(f"  Fold {fi} → {train_n} train  /  {val_n} val")

    print(f"\n  ✅  JSON written to {out_path}")
    print(f"\n  Usage in training:")
    print(f"    python main.py \\")
    print(f"      --data_dir  ./data/BraTS2023-BraTS-GLI-TrainingData \\")
    print(f"      --json_list {out_path} \\")
    print(f"      --fold 0 \\")
    print(f"      --roi_x 96 --roi_y 96 --roi_z 96")
    print(f"\n  ⚠️  Also update data_utils.py to use the corrected label transform")
    print(f"     (replace ConvertToMultiChannelBasedOnBratsClassesd)")


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Explore BraTS2023-GLI dataset")
    ap.add_argument("--data_dir",   default="./data/BraTS2023-BraTS-GLI-TrainingData")
    ap.add_argument("--out_dir",    default="./explore_output/brats2023",
                    help="Directory for PNG visualisations")
    ap.add_argument("--json_out",   default="./jsons/brats2023_folds.json",
                    help="Output path for generated training JSON")
    ap.add_argument("--max_stats",  type=int, default=50,
                    help="Cases to load for statistics")
    ap.add_argument("--max_vis",    type=int, default=3,
                    help="Cases to visualise")
    ap.add_argument("--n_folds",    type=int, default=5)
    ap.add_argument("--seed",       type=int, default=12345)
    args = ap.parse_args()

    root = Path(args.data_dir)
    if not root.exists():
        print(f"[ERROR] Not found: {root}")
        return

    cases = discover_cases(root)
    if not cases:
        print(f"[ERROR] No case subdirectories found under {root}")
        return

    section_structure(root, cases)
    section_dimensions(cases, args.max_stats)
    section_labels(cases, args.max_stats)
    section_intensity(cases, args.max_stats)
    section_visualise(cases, args.max_vis, Path(args.out_dir))
    section_generate_json(cases, Path(args.json_out), args.n_folds, args.seed)

    print("\n" + "─"*64)
    print("  Done.")
    print("─"*64 + "\n")


if __name__ == "__main__":
    main()
