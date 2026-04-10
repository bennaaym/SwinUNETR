import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
import glob

# ── CONFIG ───────────────────────────────────────────────────────────────────
DATA_DIR    = "./data/BraTS2024-BraTS-GLI-TrainingData"
PATIENT_DIR = "./data/BraTS2024-BraTS-GLI-TrainingData/BraTS-GLI-00008-100"
SLICE_IDX   = None   # None = auto-pick the slice with most tumor
# ─────────────────────────────────────────────────────────────────────────────


def load_volume(patient_dir, suffix):
    """Load a NIfTI volume from the patient folder by suffix."""
    for f in sorted(os.listdir(patient_dir)):
        if f.endswith(suffix + ".nii.gz") or f.endswith(suffix + ".nii"):
            return nib.load(os.path.join(patient_dir, f)).get_fdata()
    raise FileNotFoundError(f"No file ending in '{suffix}' found in {patient_dir}")


def labels_present(patient_dir):
    """Return the set of unique label values found in this patient's seg file."""
    try:
        vol = load_volume(patient_dir, "seg").astype(np.int32)
        return set(np.unique(vol).tolist())
    except Exception:
        return set()


def find_best_patient(data_dir, want=frozenset({1, 2, 3})):
    """
    Scan data_dir for a patient whose segmentation contains all labels in
    `want`.  Prefers -100 (pre-treatment) timepoints, then -101, etc.
    Returns the patient directory path, or None if nothing found.
    """
    candidates = sorted(glob.glob(os.path.join(data_dir, "*")))
    # score: timepoint suffix as integer (lower = earlier = preferred)
    def timepoint(path):
        name = os.path.basename(path)
        try:
            return int(name.rsplit("-", 1)[-1])
        except ValueError:
            return 999

    candidates.sort(key=timepoint)
    print(f"Scanning {len(candidates)} patients for labels {sorted(want)} ...")
    for path in candidates:
        if not os.path.isdir(path):
            continue
        present = labels_present(path)
        has_wanted = want.issubset(present)
        marker = "✓" if has_wanted else " "
        print(f"  [{marker}] {os.path.basename(path):35s}  labels: {sorted(present)}")
        if has_wanted:
            print(f"\n  → Selected: {path}\n")
            return path
    return None


# ── Find / validate patient ───────────────────────────────────────────────────
if PATIENT_DIR is None:
    PATIENT_DIR = find_best_patient(DATA_DIR, want=frozenset({1, 2, 3}))
    if PATIENT_DIR is None:
        raise RuntimeError(
            f"No patient with labels 1, 2, 3 found under {DATA_DIR}.\n"
            "Set PATIENT_DIR manually to any valid folder."
        )

print(f"Visualising: {PATIENT_DIR}")

# ── Load data ─────────────────────────────────────────────────────────────────
flair = load_volume(PATIENT_DIR, "t2f")
label = load_volume(PATIENT_DIR, "seg").astype(np.int32)

# ── Pick best slice ───────────────────────────────────────────────────────────
if SLICE_IDX is None:
    # Prefer slices that contain ET (label 3) — the hardest class to see
    et_per_slice = (label == 3).sum(axis=(0, 1))
    if et_per_slice.max() > 0:
        SLICE_IDX = int(np.argmax(et_per_slice))
    else:
        SLICE_IDX = int(np.argmax((label != 0).sum(axis=(0, 1))))

print(f"Axial slice: {SLICE_IDX}")

flair_sl = flair[:, :, SLICE_IDX].T
label_sl = label[:, :, SLICE_IDX].T

# ── Derived regions ───────────────────────────────────────────────────────────
#   TC  = Tumor Core        = label 1 (NETC) + label 3 (ET)
#   WT  = Whole Tumor       = label 1 + 2 (SNFH) + 3 + 4 (RC)
#   ET  = Enhancing Tumor   = label 3 only
TC = ((label_sl == 1) | (label_sl == 3)).astype(np.uint8)
WT = ((label_sl == 1) | (label_sl == 2) |
      (label_sl == 3) | (label_sl == 4)).astype(np.uint8)
ET = (label_sl == 3).astype(np.uint8)

# ── Helpers ───────────────────────────────────────────────────────────────────
LABEL_CMAP = plt.matplotlib.colors.ListedColormap(
    ["black", "blue", "green", "red", "yellow"]
)

def show(ax, bg, mask=None, title="", mask_color="red", alpha=0.55):
    ax.imshow(bg, cmap="gray", origin="upper")
    if mask is not None:
        overlay = np.zeros((*bg.shape, 4))
        rgba = plt.matplotlib.colors.to_rgba(mask_color)
        overlay[mask == 1] = (*rgba[:3], alpha)
        ax.imshow(overlay, origin="upper")
    ax.set_title(title, fontsize=11)
    ax.axis("off")


# ── Figure 1 — Raw labels & individual tissue types ───────────────────────────
patient_name = os.path.basename(PATIENT_DIR)
fig, axes = plt.subplots(2, 4, figsize=(22, 11))
fig.suptitle(
    f"BraTS 2024  |  {patient_name}  |  axial slice {SLICE_IDX}\n"
    "Row 1: background + raw label map + each tissue type\n"
    "Row 2: each tissue type (continued) + 3 evaluated regions",
    fontsize=11, y=1.01
)

# row 0
show(axes[0, 0], flair_sl,
     title="FLAIR scan\n(no overlay)")

axes[0, 1].imshow(label_sl, cmap=LABEL_CMAP, vmin=0, vmax=4, origin="upper")
axes[0, 1].set_title("Raw label map (0–4)", fontsize=11)
axes[0, 1].axis("off")
legend_patches = [
    mpatches.Patch(color="black",  label="0  Background"),
    mpatches.Patch(color="blue",   label="1  NETC — Necrotic Core"),
    mpatches.Patch(color="green",  label="2  SNFH — Edema"),
    mpatches.Patch(color="red",    label="3  ET   — Enhancing Tumor"),
    mpatches.Patch(color="yellow", label="4  RC   — Resection Cavity"),
]
axes[0, 1].legend(handles=legend_patches, loc="lower left", fontsize=7.5,
                  framealpha=0.8)

show(axes[0, 2], flair_sl,
     mask=(label_sl == 1), mask_color="blue",
     title="Label 1 — NETC\nNecrotic / Non-Enhancing Core")

show(axes[0, 3], flair_sl,
     mask=(label_sl == 2), mask_color="green",
     title="Label 2 — SNFH\nEdema (swollen tissue)")

# row 1
show(axes[1, 0], flair_sl,
     mask=(label_sl == 3), mask_color="red",
     title="Label 3 — ET\nEnhancing Tumor")

show(axes[1, 1], flair_sl,
     mask=(label_sl == 4), mask_color="yellow",
     title="Label 4 — RC\nResection Cavity (post-surgery)")

show(axes[1, 2], flair_sl,
     mask=TC, mask_color="cyan",
     title="TC  =  label 1 + 3\nTumor Core")

show(axes[1, 3], flair_sl,
     mask=WT, mask_color="orange",
     title="WT  =  label 1 + 2 + 3 + 4\nWhole Tumor")

plt.tight_layout()


# ── Figure 2 — The 3 evaluated regions side by side ───────────────────────────
fig2, axes2 = plt.subplots(1, 4, figsize=(22, 6))
fig2.suptitle(
    f"The 3 evaluated regions  |  {patient_name}  |  slice {SLICE_IDX}\n"
    "Each region is a combination of raw labels — they OVERLAP (ET ⊂ TC ⊂ WT)",
    fontsize=11
)

show(axes2[0], flair_sl,
     title="FLAIR (no overlay)")
show(axes2[1], flair_sl, mask=WT, mask_color="orange",
     title="WT — Whole Tumor\n(labels 1+2+3+4)  largest region → highest Dice")
show(axes2[2], flair_sl, mask=TC, mask_color="cyan",
     title="TC — Tumor Core\n(labels 1+3)  medium region")
show(axes2[3], flair_sl, mask=ET, mask_color="red",
     title="ET — Enhancing Tumor\n(label 3 only)  smallest → hardest → lowest Dice")

plt.tight_layout()
plt.show()
