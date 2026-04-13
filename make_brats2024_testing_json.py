import argparse
import json
from pathlib import Path

MODS = ["t1n", "t1c", "t2w", "t2f"]

def main():
    ap = argparse.ArgumentParser("Make BraTS2024 Testing JSON (test.py-compatible)")
    ap.add_argument("--data_dir", required=True, help="Path to BraTS2024-BraTS-GLI-TestingData root")
    ap.add_argument("--out_json", default="./jsons/brats2024_testing_for_testpy.json", help="Output JSON path")
    ap.add_argument("--relative_to", default=None,
                    help="Write paths relative to this directory (recommended: the parent of data_dir)")
    ap.add_argument("--strict", action="store_true",
                    help="Skip cases missing any modality (otherwise include and report missing)")
    ap.add_argument("--fold", type=int, default=0,
                    help="Fold value to assign to all cases (test.py uses this to choose the val split)")
    ap.add_argument("--dummy_label_name", default=None,
                    help="Relative label filename to write/use inside each case folder. "
                         "Default: <case_id>-seg.nii.gz")
    ap.add_argument("--make_dummy_labels", action="store_true",
                    help="Create zero-valued dummy *-seg.nii.gz files so test.py can load labels. "
                         "Requires nibabel+numpy installed.")
    args = ap.parse_args()

    root = Path(args.data_dir)
    if not root.exists():
        raise FileNotFoundError(f"data_dir not found: {root}")

    case_dirs = sorted([p for p in root.iterdir() if p.is_dir()])
    if not case_dirs:
        raise RuntimeError(f"No case subfolders found under: {root}")

    rel_base = Path(args.relative_to) if args.relative_to else None

    # Lazy imports only if needed
    if args.make_dummy_labels:
        import numpy as np
        import nibabel as nib

    items = []
    missing_report = []

    for case_dir in case_dirs:
        case_id = case_dir.name  # expected: BraTS-GLI-XXXXX-1XX
        img_paths = []
        missing = []

        for mod in MODS:
            p = case_dir / f"{case_id}-{mod}.nii.gz"
            if not p.exists():
                missing.append(p.name)
            else:
                img_paths.append(p)

        if missing:
            missing_report.append({"case_id": case_id, "missing": missing})
            if args.strict:
                continue

        # label path (dummy)
        label_name = args.dummy_label_name or f"{case_id}-seg.nii.gz"
        label_path = case_dir / label_name

        if args.make_dummy_labels and not label_path.exists():
            # Use t1n affine/shape as reference if available, else first available modality
            ref_img_path = (case_dir / f"{case_id}-t1n.nii.gz")
            if not ref_img_path.exists() and img_paths:
                ref_img_path = img_paths[0]
            if not ref_img_path.exists():
                missing_report.append({"case_id": case_id, "missing": ["(no modality available to build dummy label)"]})
                if args.strict:
                    continue
            ref_img = nib.load(str(ref_img_path))
            zeros = np.zeros(ref_img.shape, dtype=np.uint8)
            nib.save(nib.Nifti1Image(zeros, ref_img.affine), str(label_path))

        # stringify paths
        def fmt(p: Path) -> str:
            return str(p.relative_to(rel_base)).replace("\\", "/") if rel_base else str(p).replace("\\", "/")

        images = [fmt(p) for p in img_paths]
        label = fmt(label_path)

        items.append(
            {
                "image": images,
                "label": label,
                "fold": int(args.fold),
                "case_id": case_id,
            }
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Keep any metadata you want, but test.py only cares about "training"
    payload = {"training": items, "missing": missing_report}
    out_path.write_text(json.dumps(payload, indent=2))

    print(f"Wrote {out_path} with {len(items)} cases.")
    if missing_report:
        print(f"WARNING: {len(missing_report)} cases have missing modalities (see JSON field 'missing').")

if __name__ == "__main__":
    main()