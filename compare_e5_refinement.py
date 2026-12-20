#!/usr/bin/env python3
"""Compare pinned specialist/E5 with E5-LowSupCon; manual stages only."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from c4 import exclusive_tissue_labels, gather_spatial
from diagnose_experiments import CLASSES, feature_scores
from experiments import CONFIGS, REFINEMENT_CONFIGS, capture_encoder2, read_config, runtime_args
from models import build_model
from shared_evaluation import REGIONS, compare, summarize
from utils.checkpoint import load_model_weights
from utils.data_utils import datafold_read, get_loader

NAMES = ("specialist", "E5", "E5-LowSupCon")
DEFAULT_DIAGNOSIS = Path("runs/e2_e3_e5_diagnosis_snapshot1")
DEFAULT_LOW_RUN = Path("runs/e5_low_supcon_100ep_fold2")


def sources(diagnosis, low_run):
    return {"specialist": diagnosis / "scans/specialist",
            "E5": diagnosis / "scans/E5", "E5-LowSupCon": low_run / "evaluation"}


def _rows(diagnosis, low_run):
    rows = {name: json.loads((path / "per_scan.json").read_text()) for name, path in sources(diagnosis, low_run).items()}
    ids = {name: {r["case_id"] for r in data} for name, data in rows.items()}
    if len(set(map(frozenset, ids.values()))) != 1 or any(len(ids[n]) != len(rows[n]) for n in NAMES):
        raise ValueError("All three evaluations must contain the same unique case IDs")
    for name in NAMES[1:]:
        for a, b in zip(sorted(rows[name], key=lambda r:r["case_id"]), sorted(rows["specialist"], key=lambda r:r["case_id"])):
            if any(a[region]["reference_voxels"] != b[region]["reference_voxels"] for region in REGIONS):
                raise ValueError(f"Reference volumes differ for {name}, {a['case_id']}")
    return rows


def _patient_id(case_id):
    return case_id.rsplit("-", 1)[0]


def paired_intervals(rows, replicates=2000, seed=12345):
    rng = np.random.default_rng(seed)
    patients = sorted({_patient_id(r["case_id"]) for r in rows["specialist"]})
    grouped = {name: {_patient_id(r["case_id"]): [] for r in data} for name, data in rows.items()}
    for name, data in rows.items():
        for row in data: grouped[name][_patient_id(row["case_id"])].append(row)
    result = []
    for name in NAMES[1:]:
        for region in ("ET", "TC", "WT", "ET_TC_mean"):
            def metric(sample):
                selected = {n: [r for patient in sample for r in grouped[n][patient]] for n in ("specialist", name)}
                def score(data):
                    summary = summarize(data)
                    return summary["et_tc_mean_scan_dice"] if region == "ET_TC_mean" else summary["regions"][region]["mean_scan_dice"]
                return score(selected[name]) - score(selected["specialist"])
            observed = metric(patients)
            samples = [metric(rng.choice(patients, size=len(patients), replace=True)) for _ in range(replicates)]
            good = np.asarray([s for s in samples if s is not None and np.isfinite(s)])
            if len(good) < .95 * replicates:
                raise ValueError(f"Too few valid patient bootstrap samples for {name} {region}")
            low, high = np.quantile(good, [.025, .975])
            result.append({"model":name,"region":region,"difference_vs_specialist":observed,
                           "ci_2_5":float(low),"ci_97_5":float(high),"patients":len(patients),
                           "replicates":replicates,"seed":seed})
    return result


def segmentation(diagnosis, low_run, output):
    if output.exists() and any(output.iterdir()): raise FileExistsError(output)
    rows = _rows(diagnosis, low_run)
    output.mkdir(parents=True, exist_ok=True)
    compare(sources(diagnosis, low_run), output)
    summaries = {name:summarize(data) for name,data in rows.items()}
    table = []
    for name, summary in summaries.items():
        for region in REGIONS:
            r=summary["regions"][region]
            table.append({"model":name,"region":region,"et_tc_mean_scan_dice":summary["et_tc_mean_scan_dice"],
                          "mean_scan_dice":r["mean_scan_dice"],"mean_scan_precision":r["mean_scan_precision"],
                          "mean_scan_recall":r["mean_scan_recall"],"tp":r["pooled"]["tp"],
                          "fp":r["pooled"]["fp"],"fn":r["pooled"]["fn"],
                          "pooled_volume_ratio":r["pooled_volume_ratio"],
                          "smallest_quartile_dice":r["smallest_quartile_mean_scan_dice"],
                          "zero_overlap_cases":r["zero_overlap_cases"],
                          "negative_scans_with_prediction":r["negative_scans_with_prediction"]})
    with (output/"segmentation_detail.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    intervals=paired_intervals(rows)
    with (output/"paired_patient_ci.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(intervals[0]));writer.writeheader();writer.writerows(intervals)
    print(f"Wrote segmentation comparison to {output}")


def features(diagnosis, low_run, output, device):
    fixed_path=diagnosis/"features/fixed_feature_samples.npz"
    info=json.loads((diagnosis/"features/feature_separation.json").read_text())
    if (output/"feature_comparison.json").exists(): raise FileExistsError(output/"feature_comparison.json")
    with np.load(fixed_path) as fixed:
        old={name:fixed[name].copy() for name in ("specialist","E5")}
        labels_expected=fixed["labels"].copy()
        case_ids_expected=fixed["case_ids"].astype(str).copy()
    cfg=read_config(REFINEMENT_CONFIGS["E5-LowSupCon"])
    args=runtime_args(cfg,test_mode=True)
    dataset=get_loader(args).dataset
    _, cases=datafold_read(args.json_list,args.data_dir,fold=2)
    id_to_index={Path(case["label"]).name.removesuffix("-seg.nii.gz"):i for i,case in enumerate(cases)}
    model=build_model(args).to(device)
    checkpoint=low_run/"best_et_tc.pt"
    load_model_weights(str(checkpoint),model,fold=2,role="E5-LowSupCon feature comparison")
    model.eval()
    arrays=[]; labels_all=[]; case_all=[]
    for entry in info["per_case"]:
        case_id=entry["case_id"]
        index=id_to_index[case_id]
        batch=dataset[index]
        image,target=batch["image"],batch["label"]
        if hasattr(image,"as_tensor"):image=image.as_tensor()
        if hasattr(target,"as_tensor"):target=target.as_tensor()
        starts=entry["crop_start"]
        slices=tuple(slice(s,s+96) for s in starts)
        image=image[(...,)+slices][None].to(device)
        target=target[(...,)+slices][None].to(device)
        with torch.inference_mode(), torch.autocast(device_type="cuda",enabled=device.type=="cuda"):
            _,feature=capture_encoder2(model,image)
        if hasattr(feature,"as_tensor"):feature=feature.as_tensor()
        labels,valid=exclusive_tissue_labels(target,output_size=feature.shape[2:],exclude_ambiguous_boundaries=True)
        flat=labels.reshape(-1)
        generator=torch.Generator(device=device.type).manual_seed(12345+index)
        positions=[]
        for cls in range(4):
            candidates=((flat==cls)&valid.reshape(-1)).nonzero().flatten()
            order=torch.randperm(len(candidates),device=device,generator=generator)
            positions.append(candidates[order[:64]])
        positions=torch.cat(positions)
        selected_labels=flat[positions].cpu().numpy()
        if not np.array_equal(selected_labels,labels_expected[len(labels_all):len(labels_all)+len(selected_labels)]):
            raise ValueError(f"Fixed feature labels differ for {case_id}; use the same device as the original diagnosis")
        z=gather_spatial(feature,positions).float().cpu().numpy()
        arrays.append(z)
        labels_all.extend(selected_labels.tolist())
        case_all.extend([case_id]*len(selected_labels))
        print(f"Features {len(arrays)}/{len(info['per_case'])}: {case_id}",flush=True)
    if not np.array_equal(np.asarray(labels_all),labels_expected) or not np.array_equal(np.asarray(case_all),case_ids_expected):
        raise ValueError("Fixed feature samples do not align with prior diagnosis")
    low_features=np.concatenate(arrays)
    if any(old[name].shape!=low_features.shape for name in old): raise ValueError("Encoder feature dimensions differ")
    scores={name:feature_scores(value,labels_expected) for name,value in {**old,"E5-LowSupCon":low_features}.items()}
    output.mkdir(parents=True,exist_ok=True)
    (output/"feature_comparison.json").write_text(json.dumps({"scores":scores,"layer":"raw encoder2",
        "sampling":"Identical cases, 96^3 crops, class-balanced positions and tissue labels from prior diagnosis",
        "caution":"Spatial correlation can inflate nearest-neighbor accuracy; PCA clustering alone does not establish improved discrimination."},indent=2))
    with (output/"feature_comparison.csv").open("w",newline="") as stream:
        writer=csv.writer(stream);writer.writerow(["model","samples","within_cosine","between_cosine","separation_margin","nearest_neighbor_accuracy"])
        for name,s in scores.items():writer.writerow([name,s["samples"],s["within_cosine"],s["between_cosine"],s["separation_margin"],s["nearest_neighbor_accuracy"]])
    segmentation_rows = list(csv.DictReader((output/"segmentation_detail.csv").open())) if (output/"segmentation_detail.csv").exists() else []
    if segmentation_rows:
        by_model = {name: {r["region"]: r for r in segmentation_rows if r["model"] == name} for name in NAMES}
        with (output/"compact_comparison.csv").open("w",newline="") as stream:
            writer=csv.writer(stream)
            writer.writerow(["model","ET_TC_mean_Dice","ET_Dice","TC_Dice","WT_Dice","ET_FP","TC_FP","ET_FN","TC_FN","ET_volume_ratio","TC_volume_ratio","within_cosine","between_cosine","separation_margin","nearest_neighbor_accuracy"])
            for name in NAMES:
                regions=by_model[name]; score=scores[name]
                writer.writerow([name,regions["ET"]["et_tc_mean_scan_dice"],*[regions[r]["mean_scan_dice"] for r in ("ET","TC","WT")],
                                 regions["ET"]["fp"],regions["TC"]["fp"],regions["ET"]["fn"],regions["TC"]["fn"],
                                 regions["ET"]["pooled_volume_ratio"],regions["TC"]["pooled_volume_ratio"],
                                 score["within_cosine"],score["between_cosine"],score["separation_margin"],score["nearest_neighbor_accuracy"]])
    np.savez_compressed(output/"fixed_feature_samples_low.npz",labels=labels_expected,case_ids=case_ids_expected,features=low_features)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    combined=np.concatenate([old["specialist"],old["E5"],low_features])
    centered=combined-combined.mean(0)
    _,_,basis=np.linalg.svd(centered,full_matrices=False)
    projected=np.split(centered@basis[:2].T,3)
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),sharex=True,sharey=True)
    colors=("#333333","#009E73","#0072B2","#D55E00")
    for ax,points,name in zip(axes,projected,NAMES):
        for cls in range(4):
            mask=labels_expected==cls
            ax.scatter(points[mask,0],points[mask,1],s=5,alpha=.3,color=colors[cls],label=CLASSES[cls])
        ax.set(xlabel="Common PC1",ylabel="Common PC2",title=name)
    axes[-1].legend(fontsize=7)
    fig.tight_layout();fig.savefig(output/"fixed_validation_pca.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4))
    x=np.arange(len(NAMES))
    ax.bar(x-.18,[scores[n]["within_cosine"] for n in NAMES],.36,label="Within class")
    ax.bar(x+.18,[scores[n]["between_cosine"] for n in NAMES],.36,label="Between class")
    ax.set_xticks(x,NAMES);ax.set_ylabel("Mean cosine similarity");ax.legend()
    fig.tight_layout();fig.savefig(output/"feature_cosine.png",dpi=150);plt.close(fig)
    print(f"Wrote fixed-sample feature comparison to {output}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("segmentation","features"))
    parser.add_argument("--diagnosis",type=Path,default=DEFAULT_DIAGNOSIS)
    parser.add_argument("--low-run",type=Path,default=DEFAULT_LOW_RUN)
    parser.add_argument("--output",type=Path,default=Path("runs/e5_refinement_comparison"))
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    opts=parser.parse_args()
    if opts.stage=="segmentation":segmentation(opts.diagnosis,opts.low_run,opts.output)
    else:
        if opts.device=="cuda" and not torch.cuda.is_available():parser.error("CUDA unavailable")
        features(opts.diagnosis,opts.low_run,opts.output,torch.device(opts.device))


if __name__=="__main__":main()
