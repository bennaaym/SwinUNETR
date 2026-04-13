"""
explore_brats2024_full.py  —  BraTS 2024 GLI  comprehensive dataset audit

Outputs
-------
  • Console summary (all sections)
  • JSON report  → --json_out  (default: explore_output/brats2024_full/report.json)

Sections
--------
  1  Dataset structure & longitudinal layout
  2  Modality file audit  (missing files, shapes, voxel sizes)
  3  Intensity statistics per modality  (non-zero voxels)
  4  Global label distribution  (voxel counts, % total, imbalance ratios)
  5  Per-case label statistics  (min/max/mean voxels per label)
  6  Empty-label detection  (cases where a label is absent)
  7  Label co-occurrence matrix
  8  Label combination frequency  (clinical interpretation)
  9  Foreground / background imbalance

Run
---
  python explore_brats2024_full.py
  python explore_brats2024_full.py --data_dir /path/to/data --max_cases 200
"""

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
from tqdm import tqdm

# ── constants ──────────────────────────────────────────────────────────────────

MODALITIES = ["t1n", "t1c", "t2w", "t2f"]
MOD_FULL   = {
    "t1n": "T1 native (pre-contrast)",
    "t1c": "T1 contrast-enhanced (Gd)",
    "t2w": "T2 weighted",
    "t2f": "T2 FLAIR",
}

LABEL_INFO = {
    0: ("Background", "non-tumour brain + skull-stripped void"),
    1: ("NETC", "Necrotic/Non-Enhancing Tumor Core — dark on T1c"),
    2: ("SNFH", "Surrounding Non-Enhancing FLAIR Hyperintensity — bright T2/FLAIR"),
    3: ("ET",   "Enhancing Tumor — bright T1c; active tumour"),
    4: ("RC",   "Resection Cavity — dark T1c, very bright T2w"),
}
EXPECTED   = {0, 1, 2, 3, 4}

COMBO_INTERP = {
    (1, 2, 3, 4): "all regions — active tumour + resection cavity",
    (1, 2, 3):    "active tumour without resection cavity",
    (2, 3, 4):    "no necrotic core — resected, ET remains",
    (2, 4):       "complete response — no active tumour",
    (1, 3):       "no peri-tumoral edema",
    (2, 3):       "no necrosis, no resection cavity",
    (3, 4):       "ET + RC only",
    (1, 2):       "no enhancing tumour",
    (4,):         "only resection cavity — complete resection",
    (3,):         "ET only",
    (2,):         "edema/SNFH only",
    (1,):         "necrotic core only",
}

SEP = "─" * 68
HDR = "═" * 68


# ── helpers ────────────────────────────────────────────────────────────────────

def hdr(title: str) -> None:
    print(f"\n{HDR}\n  {title}\n{HDR}")


def patient_id(case_name: str) -> str:
    """BraTS-GLI-XXXXX-1XX  →  BraTS-GLI-XXXXX"""
    return "-".join(case_name.split("-")[:3])


def timepoint(case_name: str) -> str:
    return case_name.split("-")[-1]


def load_nifti(path: Path):
    img = nib.load(str(path))
    return np.asarray(img.dataobj), img.header


def _stats(arr: np.ndarray) -> dict:
    """Descriptive statistics over non-zero voxels."""
    v = arr[arr != 0].astype(np.float32)
    if v.size == 0:
        return {"n": 0, "mean": None, "std": None, "p1": None, "p99": None,
                "min": None, "max": None}
    return {
        "n":    int(v.size),
        "mean": float(v.mean()),
        "std":  float(v.std()),
        "p1":   float(np.percentile(v, 1)),
        "p99":  float(np.percentile(v, 99)),
        "min":  float(v.min()),
        "max":  float(v.max()),
    }


def discover_cases(root: Path) -> list:
    return sorted([p for p in root.iterdir() if p.is_dir()])


# ── section 1 — structure ──────────────────────────────────────────────────────

def sec_structure(root: Path, cases: list) -> dict:
    hdr("1 · DATASET STRUCTURE & LONGITUDINAL LAYOUT")

    patients = set(patient_id(c.name) for c in cases)
    tp_cnt   = Counter(timepoint(c.name) for c in cases)

    print(f"  Root            : {root}")
    print(f"  Total cases     : {len(cases)}")
    print(f"  Unique patients : {len(patients)}")
    print(f"  Avg timepoints  : {len(cases) / max(len(patients), 1):.2f} per patient")

    print(f"\n  Timepoint distribution:")
    for tp in sorted(tp_cnt):
        label = {
            "100": "1st post-treatment",
            "101": "2nd post-treatment",
            "102": "3rd post-treatment",
        }.get(tp, f"follow-up #{int(tp) - 99}")
        print(f"    -{tp}  {tp_cnt[tp]:5d} cases   ({label})")

    multi = {pid for pid in patients
             if sum(1 for c in cases if patient_id(c.name) == pid) > 1}
    print(f"\n  Patients with >1 timepoint : {len(multi)}")
    print(f"  ⚠  Fold splitting MUST be at patient level to prevent data leakage.")

    # sample file layout
    sample = cases[0]
    files  = sorted(f.name for f in sample.iterdir())
    print(f"\n  Example case folder ({sample.name}):")
    for f in files:
        print(f"    {f}")

    return {
        "total_cases":     len(cases),
        "unique_patients": len(patients),
        "avg_timepoints":  round(len(cases) / max(len(patients), 1), 3),
        "timepoint_counts": dict(tp_cnt),
        "multi_timepoint_patients": len(multi),
    }


# ── section 2 — modality file audit ───────────────────────────────────────────

def sec_modality_audit(cases: list, max_cases: int) -> dict:
    hdr(f"2 · MODALITY FILE AUDIT  (all {len(cases)} cases)")

    missing_files: dict  = defaultdict(list)
    shapes:        list  = []
    spacings:      list  = []
    shape_counter        = Counter()

    for c in tqdm(cases[:max_cases], desc="  §2 modality audit", unit="case"):
        stem = c.name
        for mod in MODALITIES + ["seg"]:
            suffix = f"-{mod}.nii.gz" if mod != "seg" else "-seg.nii.gz"
            p = c / f"{stem}{suffix}"
            if not p.exists():
                missing_files[mod].append(stem)

        seg_p = c / f"{stem}-seg.nii.gz"
        if seg_p.exists():
            img = nib.load(str(seg_p))
            sh  = img.shape
            sp  = tuple(round(float(x), 4) for x in img.header.get_zooms()[:3])
            shapes.append(sh)
            spacings.append(sp)
            shape_counter[sh] += 1

    print(f"\n  Missing files per modality (out of {min(max_cases, len(cases))} cases):")
    all_ok = True
    for mod in MODALITIES + ["seg"]:
        n = len(missing_files.get(mod, []))
        flag = "  ✅" if n == 0 else f"  ⚠  {n} cases missing"
        print(f"    {mod:6s}{flag}")
        if n:
            all_ok = False
    if all_ok:
        print(f"  ✅  All modality files present for every case.")

    print(f"\n  Volume shape distribution:")
    for sh, cnt in shape_counter.most_common():
        print(f"    {str(sh):20s}  {cnt:5d} cases")

    if spacings:
        sp_arr = np.array(spacings)
        print(f"\n  Voxel spacing (mm):")
        print(f"    mean  : {sp_arr.mean(0).round(4)}")
        print(f"    std   : {sp_arr.std(0).round(4)}")
        print(f"    min   : {sp_arr.min(0).round(4)}")
        print(f"    max   : {sp_arr.max(0).round(4)}")
        unique_spacings = Counter(tuple(s) for s in spacings)
        if len(unique_spacings) == 1:
            print(f"  ✅  All volumes are isotropic {spacings[0]}.")
        else:
            print(f"  ⚠  {len(unique_spacings)} distinct spacings found — check preprocessing.")

    return {
        "cases_audited": min(max_cases, len(cases)),
        "missing_files": {k: v for k, v in missing_files.items()},
        "shape_counts":  {str(k): v for k, v in shape_counter.most_common()},
        "spacing_mean":  sp_arr.mean(0).round(4).tolist() if spacings else None,
        "spacing_std":   sp_arr.std(0).round(4).tolist()  if spacings else None,
        "spacing_min":   sp_arr.min(0).round(4).tolist()  if spacings else None,
        "spacing_max":   sp_arr.max(0).round(4).tolist()  if spacings else None,
    }


# ── section 3 — intensity statistics ──────────────────────────────────────────

def sec_intensity(cases: list, max_cases: int) -> dict:
    hdr(f"3 · INTENSITY STATISTICS  ({min(max_cases, len(cases))} cases, non-zero voxels)")

    agg: dict = {m: [] for m in MODALITIES}
    for c in tqdm(cases[:max_cases], desc="  §3 intensity stats", unit="case"):
        stem = c.name
        for mod in MODALITIES:
            p = c / f"{stem}-{mod}.nii.gz"
            if p.exists():
                arr, _ = load_nifti(p)
                agg[mod].append(_stats(arr))

    fmt = f"  {'Mod':6s}  {'mean':>9}  {'std':>9}  {'p1':>9}  {'p99':>9}  {'n cases':>8}"
    print(fmt)
    print(f"  {SEP[:66]}")

    result = {}
    for mod in MODALITIES:
        s = [x for x in agg[mod] if x["mean"] is not None]
        if not s:
            print(f"  {mod:6s}  (no files found)")
            continue
        avg = lambda k: round(float(np.mean([x[k] for x in s])), 2)
        print(f"  {mod:6s}  {avg('mean'):>9.1f}  {avg('std'):>9.1f}  "
              f"{avg('p1'):>9.1f}  {avg('p99'):>9.1f}  {len(s):>8}")
        result[mod] = {
            "n_cases": len(s),
            "mean": avg("mean"), "std": avg("std"),
            "p1":   avg("p1"),   "p99": avg("p99"),
        }

    print(f"\n  Note: NormalizeIntensityd(nonzero=True, channel_wise=True) is appropriate.")
    return result


# ── section 4 — global label distribution ─────────────────────────────────────

def sec_global_labels(cases: list, max_cases: int) -> dict:
    hdr(f"4 · GLOBAL LABEL DISTRIBUTION  ({min(max_cases, len(cases))} cases)")

    total_vox = 0
    lbl_vox   = defaultdict(int)
    lbl_cases = defaultdict(int)

    for c in tqdm(cases[:max_cases], desc="  §4 global labels ", unit="case"):
        p = c / f"{c.name}-seg.nii.gz"
        if not p.exists():
            continue
        seg, _ = load_nifti(p)
        total_vox += int(seg.size)
        for lbl in np.unique(seg):
            lbl = int(lbl)
            cnt = int(np.sum(seg == lbl))
            lbl_vox[lbl]   += cnt
            lbl_cases[lbl] += 1

    unexpected = set(lbl_vox) - EXPECTED
    if unexpected:
        print(f"  ⚠  Unexpected labels found: {unexpected}")
    else:
        print(f"  ✅  Only expected labels {{0,1,2,3,4}} present.")

    bg_vox = lbl_vox.get(0, 0)
    fg_vox = sum(v for k, v in lbl_vox.items() if k != 0)

    print(f"\n  Total voxels   : {total_vox:,}")
    print(f"  Foreground     : {fg_vox:,}  ({100*fg_vox/max(total_vox,1):.2f}%)")
    print(f"  Background     : {bg_vox:,}  ({100*bg_vox/max(total_vox,1):.2f}%)")
    print(f"  BG : FG ratio  : {bg_vox/max(fg_vox,1):.1f} : 1  ← severe imbalance")

    print(f"\n  {'Lbl':>4}  {'Name':8s}  {'Voxels':>16}  {'% total':>9}  "
          f"{'% fg':>8}  {'# cases':>8}  Description")
    print(f"  {SEP}")
    result = {}
    for lbl in sorted(lbl_vox):
        pct_t  = 100.0 * lbl_vox[lbl] / max(total_vox, 1)
        pct_fg = 100.0 * lbl_vox[lbl] / max(fg_vox, 1) if lbl != 0 else 0.0
        name, desc = LABEL_INFO.get(lbl, ("?", ""))[:2]
        print(f"  {lbl:>4}  {name:8s}  {lbl_vox[lbl]:>16,}  {pct_t:>8.4f}%  "
              f"{pct_fg:>7.2f}%  {lbl_cases[lbl]:>8}  {desc}")
        result[str(lbl)] = {
            "name":       LABEL_INFO.get(lbl, ("?",))[0],
            "voxels":     lbl_vox[lbl],
            "pct_total":  round(pct_t, 4),
            "pct_fg":     round(pct_fg, 4),
            "n_cases":    lbl_cases[lbl],
        }

    # imbalance between foreground labels
    fg_labels = {k: v for k, v in lbl_vox.items() if k != 0}
    if fg_labels:
        dominant = max(fg_labels, key=fg_labels.get)
        rarest   = min(fg_labels, key=fg_labels.get)
        ratio    = fg_labels[dominant] / max(fg_labels[rarest], 1)
        print(f"\n  Most common fg label  : {dominant} ({LABEL_INFO[dominant][0]})  "
              f"{fg_labels[dominant]:,} vox")
        print(f"  Rarest  fg label      : {rarest} ({LABEL_INFO[rarest][0]})  "
              f"{fg_labels[rarest]:,} vox")
        print(f"  Imbalance ratio       : {ratio:.1f} : 1")
        result["fg_imbalance_ratio"] = round(ratio, 2)

    result["total_voxels"]   = total_vox
    result["fg_voxels"]      = fg_vox
    result["bg_voxels"]      = bg_vox
    result["bg_fg_ratio"]    = round(bg_vox / max(fg_vox, 1), 2)
    return result


# ── section 5 — per-case label statistics ─────────────────────────────────────

def sec_per_case_stats(cases: list, max_cases: int) -> dict:
    hdr(f"5 · PER-CASE LABEL STATISTICS  ({min(max_cases, len(cases))} cases)")

    per_lbl: dict = defaultdict(list)   # lbl → [voxel counts across cases where present]

    for c in tqdm(cases[:max_cases], desc="  §5 per-case stats ", unit="case"):
        p = c / f"{c.name}-seg.nii.gz"
        if not p.exists():
            continue
        seg, _ = load_nifti(p)
        for lbl in [1, 2, 3, 4]:
            cnt = int(np.sum(seg == lbl))
            if cnt > 0:
                per_lbl[lbl].append(cnt)

    print(f"\n  Per-case voxel counts (only cases where label is present):")
    print(f"  {'Lbl':>4}  {'Name':8s}  {'n present':>10}  {'mean':>9}  "
          f"{'std':>9}  {'min':>9}  {'median':>9}  {'max':>9}")
    print(f"  {SEP}")

    result = {}
    for lbl in [1, 2, 3, 4]:
        vals = per_lbl[lbl]
        name = LABEL_INFO[lbl][0]
        if not vals:
            print(f"  {lbl:>4}  {name:8s}  (never present in sample)")
            result[str(lbl)] = None
            continue
        v = np.array(vals)
        print(f"  {lbl:>4}  {name:8s}  {len(v):>10}  {v.mean():>9.0f}  "
              f"{v.std():>9.0f}  {v.min():>9}  {int(np.median(v)):>9}  {v.max():>9}")
        result[str(lbl)] = {
            "n_cases_present": len(v),
            "mean":   round(float(v.mean()), 1),
            "std":    round(float(v.std()),  1),
            "min":    int(v.min()),
            "median": int(np.median(v)),
            "max":    int(v.max()),
        }
    return result


# ── section 6 — empty label detection ─────────────────────────────────────────

def sec_empty_labels(cases: list, max_cases: int) -> dict:
    hdr(f"6 · EMPTY-LABEL DETECTION  ({min(max_cases, len(cases))} cases)")

    empty: dict   = defaultdict(list)   # lbl → [case names]
    no_tumour     = []

    for c in tqdm(cases[:max_cases], desc="  §6 empty labels  ", unit="case"):
        p = c / f"{c.name}-seg.nii.gz"
        if not p.exists():
            continue
        seg, _ = load_nifti(p)
        present = set(int(v) for v in np.unique(seg)) - {0}
        if not present:
            no_tumour.append(c.name)
        for lbl in [1, 2, 3, 4]:
            if lbl not in present:
                empty[lbl].append(c.name)

    n = min(max_cases, len(cases))
    print(f"\n  Cases with zero tumour voxels  : {len(no_tumour)}")
    if no_tumour:
        for case in no_tumour[:5]:
            print(f"    {case}")
        if len(no_tumour) > 5:
            print(f"    ... and {len(no_tumour)-5} more")

    print(f"\n  Cases where label is absent (label = 0 voxels):")
    print(f"  {'Lbl':>4}  {'Name':8s}  {'# absent':>10}  {'% of sample':>12}")
    print(f"  {SEP[:50]}")
    result = {"no_tumour_cases": no_tumour}
    for lbl in [1, 2, 3, 4]:
        cnt  = len(empty[lbl])
        pct  = 100.0 * cnt / max(n, 1)
        name = LABEL_INFO[lbl][0]
        flag = "  ← Dice undefined → use get_not_nans=True" if cnt > 0 else ""
        print(f"  {lbl:>4}  {name:8s}  {cnt:>10}  {pct:>11.1f}%{flag}")
        result[str(lbl)] = {"n_absent": cnt, "pct_absent": round(pct, 2),
                             "absent_cases": empty[lbl]}

    print(f"\n  ⚠  For labels that are absent in some cases, ensure your Dice metric")
    print(f"     uses  get_not_nans=True  (MONAI DiceMetric default).")
    return result


# ── section 7 — co-occurrence matrix ──────────────────────────────────────────

def sec_cooccurrence(cases: list, max_cases: int) -> dict:
    hdr(f"7 · LABEL CO-OCCURRENCE MATRIX  ({min(max_cases, len(cases))} cases)")

    fg_labels = [1, 2, 3, 4]
    co = np.zeros((4, 4), dtype=int)
    present_all: list = []

    for c in tqdm(cases[:max_cases], desc="  §7 co-occurrence  ", unit="case"):
        p = c / f"{c.name}-seg.nii.gz"
        if not p.exists():
            continue
        seg, _ = load_nifti(p)
        present = set(int(v) for v in np.unique(seg)) - {0}
        present_all.append(present)
        for i, a in enumerate(fg_labels):
            for j, b in enumerate(fg_labels):
                if a in present and b in present:
                    co[i][j] += 1

    n = len(present_all)
    print(f"\n  Cell = number of cases where BOTH labels appear together")
    print(f"  Diagonal = cases where that label is present at all")
    print()
    header = f"  {'':6s}" + "".join(f"  {LABEL_INFO[l][0]:>6s}" for l in fg_labels)
    print(header)
    for i, a in enumerate(fg_labels):
        row = f"  {LABEL_INFO[a][0]:6s}" + "".join(f"  {co[i][j]:>6}" for j in range(4))
        print(row)

    print(f"\n  (out of {n} cases with segmentation files)")

    result = {}
    for i, a in enumerate(fg_labels):
        result[str(a)] = {}
        for j, b in enumerate(fg_labels):
            result[str(a)][str(b)] = int(co[i][j])
    return result


# ── section 8 — label combination frequency ───────────────────────────────────

def sec_combinations(cases: list, max_cases: int) -> dict:
    hdr(f"8 · LABEL COMBINATION FREQUENCY  ({min(max_cases, len(cases))} cases)")

    combo_cnt = Counter()
    for c in tqdm(cases[:max_cases], desc="  §8 combinations  ", unit="case"):
        p = c / f"{c.name}-seg.nii.gz"
        if not p.exists():
            continue
        seg, _  = load_nifti(p)
        present = tuple(sorted(set(int(v) for v in np.unique(seg)) - {0}))
        combo_cnt[present] += 1

    total = sum(combo_cnt.values())
    print(f"\n  {'Combination':30s}  {'# cases':>8}  {'%':>7}  Clinical interpretation")
    print(f"  {SEP}")
    result = []
    for combo, cnt in combo_cnt.most_common():
        pct    = 100.0 * cnt / max(total, 1)
        interp = COMBO_INTERP.get(combo, "other combination")
        print(f"  {str(combo):30s}  {cnt:>8}  {pct:>6.1f}%  {interp}")
        result.append({
            "labels":  list(combo),
            "n_cases": cnt,
            "pct":     round(pct, 2),
            "interp":  interp,
        })
    return result


# ── section 9 — foreground/background imbalance summary ───────────────────────

def sec_imbalance(cases: list, max_cases: int) -> dict:
    hdr(f"9 · FOREGROUND / BACKGROUND IMBALANCE  ({min(max_cases, len(cases))} cases)")

    ratios   = []
    fg_fracs = []

    for c in tqdm(cases[:max_cases], desc="  §9 imbalance     ", unit="case"):
        p = c / f"{c.name}-seg.nii.gz"
        if not p.exists():
            continue
        seg, _ = load_nifti(p)
        total  = seg.size
        fg     = int(np.sum(seg > 0))
        bg     = total - fg
        if fg > 0:
            ratios.append(bg / fg)
            fg_fracs.append(fg / total)

    if not ratios:
        print("  No segmentation files found.")
        return {}

    r = np.array(ratios)
    f = np.array(fg_fracs)

    print(f"\n  Foreground fraction per case (fg voxels / total voxels):")
    print(f"    mean   : {f.mean()*100:.3f}%")
    print(f"    median : {np.median(f)*100:.3f}%")
    print(f"    min    : {f.min()*100:.3f}%")
    print(f"    max    : {f.max()*100:.3f}%")

    print(f"\n  Background : Foreground ratio per case:")
    print(f"    mean   : {r.mean():.1f} : 1")
    print(f"    median : {np.median(r):.1f} : 1")
    print(f"    min    : {r.min():.1f} : 1")
    print(f"    max    : {r.max():.1f} : 1")

    print(f"\n  ⚠  Dice loss handles this naturally — cross-entropy would require")
    print(f"     heavy class weighting or oversampling due to this imbalance.")

    # histogram buckets
    buckets = [0, 0.01, 0.02, 0.05, 0.10, 0.20, 1.0]
    print(f"\n  Distribution of fg fraction:")
    for lo, hi in zip(buckets, buckets[1:]):
        cnt  = int(np.sum((f >= lo) & (f < hi)))
        pct  = 100.0 * cnt / max(len(f), 1)
        bar  = "█" * int(pct / 2)
        print(f"    [{lo:.2f}, {hi:.2f})  {cnt:5d} cases  {pct:5.1f}%  {bar}")

    return {
        "fg_frac_mean":   round(float(f.mean()), 5),
        "fg_frac_median": round(float(np.median(f)), 5),
        "fg_frac_min":    round(float(f.min()), 5),
        "fg_frac_max":    round(float(f.max()), 5),
        "bg_fg_ratio_mean":   round(float(r.mean()), 2),
        "bg_fg_ratio_median": round(float(np.median(r)), 2),
        "bg_fg_ratio_min":    round(float(r.min()), 2),
        "bg_fg_ratio_max":    round(float(r.max()), 2),
    }


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="BraTS 2024 GLI comprehensive data audit")
    ap.add_argument("--data_dir",  default="./data/BraTS2024-BraTS-GLI-TrainingData",
                    help="Path to training data root")
    ap.add_argument("--json_out",  default="./explore_output/brats2024_full/report.json",
                    help="Output path for JSON summary")
    ap.add_argument("--max_cases", type=int, default=None,
                    help="Max cases to analyse (default: all)")
    args = ap.parse_args()

    root = Path(args.data_dir)
    if not root.exists():
        print(f"[ERROR] Data directory not found: {root}")
        return

    cases = discover_cases(root)
    if not cases:
        print(f"[ERROR] No case subdirectories found under {root}")
        return

    max_c = args.max_cases if args.max_cases else len(cases)
    print(f"\n  Analysing {min(max_c, len(cases))} / {len(cases)} cases...")

    report = {}
    report["structure"]    = sec_structure(root, cases)
    report["modalities"]   = sec_modality_audit(cases, max_c)
    report["intensity"]    = sec_intensity(cases, max_c)
    report["global_labels"]= sec_global_labels(cases, max_c)
    report["per_case"]     = sec_per_case_stats(cases, max_c)
    report["empty_labels"] = sec_empty_labels(cases, max_c)
    report["cooccurrence"] = sec_cooccurrence(cases, max_c)
    report["combinations"] = sec_combinations(cases, max_c)
    report["imbalance"]    = sec_imbalance(cases, max_c)

    # save JSON
    out_path = Path(args.json_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    print(f"\n{HDR}")
    print(f"  ✅  JSON report saved → {out_path}")
    print(f"{HDR}\n")


if __name__ == "__main__":
    main()
