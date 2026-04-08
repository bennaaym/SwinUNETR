"""
explore_brats2024.py  —  BraTS 2024 GLI  (Post-treatment Glioma)

What this script does:
  1. Scans dataset structure and prints a summary
  2. Checks label values and their distributions (per-case and overall)
  3. Analyses longitudinal structure (same patient, multiple timepoints)
  4. Reports volume dimensions and voxel spacing
  5. Reports per-modality intensity statistics
  6. Saves a visualisation PNG for sample cases
  7. Generates a 5-fold JSON with PATIENT-LEVEL fold splitting
     (prevents data leakage when the same patient has multiple timepoints)

Confirmed dataset facts (from direct inspection):
  - 1,350 cases,  IDs: BraTS-GLI-XXXXX-1XX  (-1XX = post-treatment follow-up)
  - Volume shape : 182 x 218 x 182,  1 mm isotropic  (≠ BraTS2023 240×240×155)
  - Labels       : variable per case — partial absence is common
      0 = Background
      1 = NETC – Necrotic / Non-Enhancing Tumor Core
      2 = SNFH – Surrounding Non-Enhancing FLAIR Hyperintensity  (≈ edema)
      3 = ET   – Enhancing Tumor
      4 = RC   – Resection Cavity  ← NEW vs 2023
  - Modalities   : t1n  t1c  t2w  t2f

Three channel-mapping options for training (pick one before training):
  Option A — 3ch, RC excluded (simplest, closest to BraTS2023):
    TC = label 1 | label 3
    WT = label 1 | label 2 | label 3
    ET = label 3

  Option B — 3ch, RC included in WT (recommended for post-treatment):
    TC = label 1 | label 3
    WT = label 1 | label 2 | label 3 | label 4
    ET = label 3

  Option C — 4ch, RC as its own channel (needs out_channels=4 in model):
    TC = label 1 | label 3
    WT = label 1 | label 2 | label 3 | label 4
    ET = label 3
    RC = label 4

Run:
  python explore_brats2024.py --data_dir ./data/BraTS2024-BraTS-GLI-TrainingData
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
    0: ("Background", "black",
        ""),
    1: ("NETC – Necrotic/Non-Enh. Core", "red",
        "hypo-intense on T1c; dead/non-perfused tissue"),
    2: ("SNFH – FLAIR Hyperintensity",   "green",
        "bright T2/FLAIR; peri-tumoral edema/infiltration"),
    3: ("ET   – Enhancing Tumor",        "yellow",
        "hyper-intense T1c; active tumor, Gd crosses BBB"),
    4: ("RC   – Resection Cavity",       "cyan",
        "dark T1c, very bright T2w, FLAIR-suppressed (CSF-like)"),
}
EXPECTED_LABELS = {0, 1, 2, 3, 4}

# ─ channel mapping options ────────────────────────────────────────────────────
OPTION_A = {               # 3ch, RC excluded
    "TC": lambda l: np.isin(l, [1, 3]),
    "WT": lambda l: np.isin(l, [1, 2, 3]),
    "ET": lambda l: l == 3,
}
OPTION_B = {               # 3ch, RC in WT
    "TC": lambda l: np.isin(l, [1, 3]),
    "WT": lambda l: np.isin(l, [1, 2, 3, 4]),
    "ET": lambda l: l == 3,
}
OPTION_C = {               # 4ch, RC separate
    "TC": lambda l: np.isin(l, [1, 3]),
    "WT": lambda l: np.isin(l, [1, 2, 3, 4]),
    "ET": lambda l: l == 3,
    "RC": lambda l: l == 4,
}
LEGACY = {                 # BraTS2021 transform — WRONG: maps RC→ET
    "TC": lambda l: np.isin(l, [1, 4]),
    "WT": lambda l: np.isin(l, [1, 2, 4]),
    "ET": lambda l: l == 4,
}

SEG_COLOURS = {0:[0,0,0], 1:[1,0,0], 2:[0,1,0], 3:[1,1,0], 4:[0,1,1]}

# ── helpers ────────────────────────────────────────────────────────────────────

def hdr(title: str):
    print(f"\n{'═'*64}")
    print(f"  {title}")
    print(f"{'═'*64}")


def discover_cases(root: Path) -> list[Path]:
    return sorted([p for p in root.iterdir() if p.is_dir()])


def patient_id(case_name: str) -> str:
    """BraTS-GLI-XXXXX-1XX → BraTS-GLI-XXXXX"""
    parts = case_name.split("-")
    return "-".join(parts[:3])   # BraTS-GLI-XXXXX


def timepoint(case_name: str) -> str:
    return case_name.split("-")[-1]  # '100', '101', ...


def load_vol(path: Path) -> tuple[np.ndarray, object]:
    img = nib.load(str(path))
    return np.asarray(img.dataobj), img.header


def nonzero_stats(arr: np.ndarray) -> dict:
    v = arr[arr != 0].astype(np.float32)
    if v.size == 0:
        return dict(mean=0.0, std=0.0, p1=0.0, p99=0.0)
    return dict(mean=float(v.mean()), std=float(v.std()),
                p1=float(np.percentile(v, 1)), p99=float(np.percentile(v, 99)))

# ── sections ───────────────────────────────────────────────────────────────────

def section_structure(root: Path, cases: list[Path]):
    hdr("1 · DATASET STRUCTURE & LONGITUDINAL DESIGN")
    print(f"  Root  : {root}")
    print(f"  Cases : {len(cases)}")

    # file layout
    sample = cases[0]
    print(f"\n  Example case folder → {sample.name}/")
    for f in sorted(sample.iterdir()):
        print(f"    {f.name}")

    # timepoint distribution
    tp_counter = Counter(timepoint(c.name) for c in cases)
    print(f"\n  Timepoint breakdown  (suffix = follow-up visit number):")
    for tp in sorted(tp_counter):
        desc = {
            "100": "1st post-treatment scan",
            "101": "2nd post-treatment scan",
            "102": "3rd post-treatment scan",
        }.get(tp, f"follow-up #{int(tp)-99}")
        print(f"    -{tp}  →  {tp_counter[tp]:4d} cases  ({desc})")

    # unique patients
    patients = set(patient_id(c.name) for c in cases)
    print(f"\n  Unique patients : {len(patients)}")
    print(f"  Avg timepoints  : {len(cases)/len(patients):.2f} per patient")
    print(f"\n  ⚠️  Same patient can appear multiple times (-100, -101, ...).")
    print(f"      Fold splitting MUST be done at patient level to prevent data leakage.")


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
    print(f"  Unique shapes : {set(shapes)}")
    sp = np.array(spacings)
    print(f"  Spacing (mm)  : mean={sp.mean(0).round(3)}  "
          f"min={sp.min(0).round(3)}  max={sp.max(0).round(3)}")
    print(f"\n  ⚠️  Shape 182×218×182 is different from BraTS2023 (240×240×155).")
    print(f"      roi_x=roi_y=roi_z=96 still fits comfortably inside 182.")
    print(f"      Do NOT hardcode 240×240×155 anywhere in preprocessing.")


def section_labels(cases: list[Path], n: int):
    hdr(f"3 · LABEL ANALYSIS  (first {n} cases)")

    total_vox = 0
    lbl_vox   = defaultdict(int)
    lbl_cases = defaultdict(int)
    combo_cnt = Counter()

    ch_A = defaultdict(int)
    ch_B = defaultdict(int)
    ch_C = defaultdict(int)
    ch_L = defaultdict(int)

    for c in cases[:n]:
        p = c / f"{c.name}-seg.nii.gz"
        if not p.exists():
            continue
        seg, _ = load_vol(p)
        total_vox += seg.size
        present = set(int(v) for v in np.unique(seg))
        nz = tuple(sorted(present - {0}))
        combo_cnt[nz] += 1
        for lbl in present:
            lbl_vox[lbl]   += int(np.sum(seg == lbl))
            lbl_cases[lbl] += 1
        for ch, fn in OPTION_A.items(): ch_A[ch] += int(fn(seg).sum())
        for ch, fn in OPTION_B.items(): ch_B[ch] += int(fn(seg).sum())
        for ch, fn in OPTION_C.items(): ch_C[ch] += int(fn(seg).sum())
        for ch, fn in LEGACY.items():   ch_L[ch] += int(fn(seg).sum())

    found = sorted(lbl_vox)
    unexpected = set(found) - EXPECTED_LABELS
    print(f"  Labels found    : {found}")
    if unexpected:
        print(f"  ⚠️  Unexpected  : {unexpected}")
    else:
        print(f"  ✅  Labels are within expected BraTS2024 set {{0,1,2,3,4}}")

    print(f"\n  {'Lbl':>4}  {'Voxels':>14}  {'% total':>9}  "
          f"{'# cases':>8}  Meaning  |  MRI signal")
    print(f"  {'─'*4}  {'─'*14}  {'─'*9}  {'─'*8}  {'─'*60}")
    for lbl in found:
        pct  = 100.0 * lbl_vox[lbl] / total_vox if total_vox else 0.0
        info = LABEL_INFO.get(lbl, ("Unknown", "", ""))
        name, _, note = info
        print(f"  {lbl:>4}  {lbl_vox[lbl]:>14,}  {pct:>8.4f}%  "
              f"{lbl_cases[lbl]:>8}  {name:35s}  {note}")

    # label combinations per case
    print(f"\n  Label combinations present per case (non-zero labels):")
    print(f"  {'Combination':30s}  {'# cases':>8}  {'%':>7}  Clinical interpretation")
    print(f"  {'─'*30}  {'─'*8}  {'─'*7}  {'─'*40}")
    total_cases = sum(combo_cnt.values())
    for combo, cnt in combo_cnt.most_common():
        pct  = 100.0 * cnt / total_cases if total_cases else 0.0
        interp = {
            (1,2,3,4): "all regions — active tumor + resection",
            (2,3,4):   "no necrotic core — resected, ET remains",
            (2,4):     "complete response — no active tumor",
            (1,2,3):   "active tumor, no resection cavity",
            (1,3):     "no edema detected",
            (2,3):     "no necrosis, no cavity",
            (3,4):     "ET + RC only",
            (4,):      "only resection cavity",
            (2,):      "edema only",
            (3,):      "ET only",
        }.get(combo, "other")
        print(f"  {str(combo):30s}  {cnt:>8}  {pct:>6.1f}%  {interp}")

    # channel mapping comparison
    def _print_ch(title, d, defs):
        print(f"\n  {title}:")
        print(f"  {'Ch':5}  {'Voxels':>14}  Definition")
        print(f"  {'─'*5}  {'─'*14}  {'─'*35}")
        for ch, vox in d.items():
            flag = "  ⚠️  zero!" if vox == 0 else ""
            print(f"  {ch:5}  {vox:>14,}  {defs.get(ch,'')}{flag}")

    _print_ch("❌  Legacy BraTS2021 transform  (RC mapped to ET channel!)",
              ch_L, {"TC":"lbl 1|4", "WT":"lbl 1|2|4", "ET":"lbl 4  ← Resection Cavity!"})
    _print_ch("✅  Option A — 3ch, RC excluded",
              ch_A, {"TC":"lbl 1|3", "WT":"lbl 1|2|3", "ET":"lbl 3"})
    _print_ch("✅  Option B — 3ch, RC in WT  (recommended)",
              ch_B, {"TC":"lbl 1|3", "WT":"lbl 1|2|3|4", "ET":"lbl 3"})
    _print_ch("✅  Option C — 4ch, RC separate  (needs out_channels=4)",
              ch_C, {"TC":"lbl 1|3", "WT":"lbl 1|2|3|4", "ET":"lbl 3", "RC":"lbl 4"})


def section_intensity(cases: list[Path], n: int):
    hdr(f"4 · INTENSITY STATISTICS  (first {n} cases, non-zero voxels)")
    agg = {m: [] for m in MODALITIES}
    for c in cases[:n]:
        for mod in MODALITIES:
            p = c / f"{c.name}-{mod}.nii.gz"
            if p.exists():
                arr, _ = load_vol(p)
                agg[mod].append(nonzero_stats(arr))

    print(f"\n  {'Mod':5}  {'mean':>9}  {'std':>9}  {'p1':>9}  {'p99':>9}  n")
    print(f"  {'─'*5}  {'─'*9}  {'─'*9}  {'─'*9}  {'─'*9}  ──")
    for mod in MODALITIES:
        s = agg[mod]
        if not s:
            print(f"  {mod:5}  (no files)")
            continue
        def avg(k): return np.mean([x[k] for x in s])
        print(f"  {mod:5}  {avg('mean'):>9.1f}  {avg('std'):>9.1f}  "
              f"{avg('p1'):>9.1f}  {avg('p99'):>9.1f}  {len(s)}")

    print(f"\n  NormalizeIntensityd(nonzero=True, channel_wise=True) is correct.")
    print(f"  Post-treatment MRI may have broader intensity ranges than pre-treatment.")


def section_visualise(cases: list[Path], n: int, out_dir: Path):
    hdr(f"5 · VISUALISATION  (saving {n} PNGs to {out_dir})")
    out_dir.mkdir(parents=True, exist_ok=True)

    def seg_rgb(seg2d):
        rgb = np.zeros((*seg2d.shape, 3), dtype=float)
        for lbl, col in SEG_COLOURS.items():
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

        z = int((seg > 0).sum(axis=(0, 1)).argmax())
        present_lbls = [l for l in [1, 2, 3, 4] if np.any(seg == l)]

        fig, axes = plt.subplots(1, 5, figsize=(22, 4))
        title_parts = [f"BraTS2024-GLI  |  {stem}  |  axial z={z}"]
        title_parts.append(f"Labels present: {sorted(present_lbls)}")
        fig.suptitle("   ".join(title_parts), fontsize=9)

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
        patches = [
            mpatches.Patch(color=LABEL_INFO[l][1], label=f"{l}: {LABEL_INFO[l][0]}")
            for l in present_lbls
        ]
        ax.legend(handles=patches, loc="lower right", fontsize=6)
        ax.set_title("Segmentation on T1c", fontsize=8)
        ax.axis("off")

        out = out_dir / f"{stem}.png"
        plt.tight_layout()
        plt.savefig(str(out), dpi=120, bbox_inches="tight")
        plt.close()
        print(f"  Saved {out.name}")


def section_generate_json(
    cases: list[Path], out_path: Path, n_folds: int, seed: int, option: str
):
    hdr(f"6 · JSON GENERATION  → {out_path}  (option={option}, {n_folds} folds, seed={seed})")

    # ── patient-level fold assignment (no data leakage) ────────────────────────
    patients = sorted(set(patient_id(c.name) for c in cases))
    random.seed(seed)
    random.shuffle(patients)
    patient_fold = {pid: i % n_folds for i, pid in enumerate(patients)}

    entries = []
    for c in cases:
        stem = c.name
        fold = patient_fold[patient_id(stem)]
        entry = {
            "image": [
                f"{stem}/{stem}-t1n.nii.gz",
                f"{stem}/{stem}-t1c.nii.gz",
                f"{stem}/{stem}-t2w.nii.gz",
                f"{stem}/{stem}-t2f.nii.gz",
            ],
            "label":    f"{stem}/{stem}-seg.nii.gz",
            "fold":     fold,
            "patient":  patient_id(stem),
            "timepoint": timepoint(stem),
        }
        entries.append(entry)

    payload = {
        "channel_option": option,
        "label_mapping": {
            "1": "NETC", "2": "SNFH", "3": "ET", "4": "RC"
        },
        "training": entries,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    fold_counts = Counter(e["fold"] for e in entries)
    print(f"  Total cases    : {len(entries)}")
    print(f"  Unique patients: {len(patients)}")
    for fi in range(n_folds):
        val_n   = fold_counts[fi]
        train_n = len(entries) - val_n
        print(f"  Fold {fi} → {train_n} train  /  {val_n} val")

    print(f"\n  ✅  JSON written to {out_path}")
    print(f"\n  Usage in training (requires updating data_utils.py for correct labels):")
    print(f"    python main.py \\")
    print(f"      --data_dir  ./data/BraTS2024-BraTS-GLI-TrainingData \\")
    print(f"      --json_list {out_path} \\")
    print(f"      --fold 0 \\")
    print(f"      --roi_x 96 --roi_y 96 --roi_z 96")
    print(f"\n  ⚠️  Changes needed in data_utils.py before training:")
    print(f"      1. Replace ConvertToMultiChannelBasedOnBratsClassesd")
    print(f"         with the channel mapping for Option {option}")
    if option == "C":
        print(f"      2. Change out_channels=4 in main.py (model & loss)")


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Explore BraTS2024-GLI dataset")
    ap.add_argument("--data_dir",   default="./data/BraTS2024-BraTS-GLI-TrainingData")
    ap.add_argument("--out_dir",    default="./explore_output/brats2024",
                    help="Directory for PNG visualisations")
    ap.add_argument("--json_out",   default="./jsons/brats2024_folds.json",
                    help="Output path for generated training JSON")
    ap.add_argument("--max_stats",  type=int, default=50)
    ap.add_argument("--max_vis",    type=int, default=3)
    ap.add_argument("--n_folds",    type=int, default=5)
    ap.add_argument("--seed",       type=int, default=12345)
    ap.add_argument("--option",     default="B", choices=["A","B","C"],
                    help="Channel mapping option for RC label (see docstring)")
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
    section_generate_json(cases, Path(args.json_out), args.n_folds, args.seed, args.option)

    print("\n" + "─"*64)
    print("  Done.")
    print("─"*64 + "\n")


if __name__ == "__main__":
    main()
