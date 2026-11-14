# Copyright 2020 - 2022 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
import shutil
import time

import numpy as np
import torch
import torch.nn.parallel
import torch.utils.data.distributed
import torch.nn.functional as F
from tensorboardX import SummaryWriter
from torch.cuda.amp import autocast
from models import (
    forward_with_deepest_feature,
    forward_with_high_resolution_features,
    supports_modality_mask,
)
from utils.checkpoint import load_checkpoint_file, save_training_checkpoint
from utils.modality import apply_fixed_modality_mask, apply_random_modality_mask
from utils.utils import AverageMeter, distributed_all_gather

from monai.data import MetaTensor, decollate_batch


_REGION_CHANNELS = {"tc": 0, "wt": 1, "et": 2}
_B1_NO_T1C_REFERENCE = {"ET": 0.340532, "TC": 0.371140, "WT": 0.876264, "mean": 0.529312}
_B5_COMPARISON_MEANS = {
    "B1-weighted": {
        "all": 0.801488,
        "no_t1n": 0.772250,
        "no_t1c": 0.529312,
        "no_t2w": 0.790050,
        "no_t2f": 0.766046,
    },
    "B4c-deep": {
        "all": 0.801742,
        "no_t1n": 0.773737,
        "no_t1c": 0.527446,
        "no_t2w": 0.791780,
        "no_t2f": 0.765834,
    },
}


def output_kd_loss(student_logits, teacher_logits, region_weights):
    """Soft output-level BCE, mapped onto this project's TC/WT/ET channel order."""
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"Student and teacher logits must have identical shapes, got "
            f"{tuple(student_logits.shape)} and {tuple(teacher_logits.shape)}"
        )
    if student_logits.ndim < 2 or student_logits.shape[1] != 3:
        raise ValueError(f"Expected three output channels, got {tuple(student_logits.shape)}")
    teacher_probabilities = torch.sigmoid(teacher_logits).detach()
    kd_voxel = F.binary_cross_entropy_with_logits(
        student_logits, teacher_probabilities, reduction="none"
    )
    spatial_dims = tuple(range(2, kd_voxel.ndim))
    kd_per_channel = kd_voxel.mean(dim=(0, *spatial_dims))
    losses = {name: kd_per_channel[channel] for name, channel in _REGION_CHANNELS.items()}
    total = sum(float(region_weights[name]) * losses[name] for name in ("et", "tc", "wt"))
    return total, losses


def feature_kd_loss(student_feature, teacher_feature):
    """L1 match one same-shaped feature level without teacher gradients."""
    if student_feature.shape != teacher_feature.shape:
        raise ValueError(
            f"Student and teacher features must have identical shapes, got "
            f"{tuple(student_feature.shape)} and {tuple(teacher_feature.shape)}"
        )
    return torch.mean(torch.abs(student_feature - teacher_feature.detach()))


def residual_prediction_loss(delta_pred, teacher_feature, student_feature):
    """B4c L1 residual objective with an explicitly detached target."""
    if delta_pred.shape != student_feature.shape or teacher_feature.shape != student_feature.shape:
        raise ValueError(
            "B4c residual tensors must have identical shapes: pred={} teacher={} student={}".format(
                tuple(delta_pred.shape), tuple(teacher_feature.shape), tuple(student_feature.shape)
            )
        )
    delta_target = (teacher_feature - student_feature).detach()
    return torch.mean(torch.abs(delta_pred - delta_target)), delta_target


def b6_segmentation_loss(logits, target, delta_logits, dice_loss, bce_weight=0.5, delta_reg_weight=1e-4):
    """Direct sigmoid Dice+BCE objective on repository channels TC=0 and ET=2."""
    selected = (0, 2)
    region_logits = logits[:, selected]
    region_target = target[:, selected]
    dice = dice_loss(region_logits, region_target)
    bce = F.binary_cross_entropy_with_logits(region_logits, region_target)
    delta_regularization = torch.mean(delta_logits.square())
    total = dice + float(bce_weight) * bce + float(delta_reg_weight) * delta_regularization
    return total, {"dice": dice, "bce": bce, "delta_regularization": delta_regularization}


def _select_active_samples(tensor, indices):
    """Avoid a full-tensor copy when every sample in the batch is active."""
    if indices.numel() == tensor.shape[0]:
        return tensor
    return tensor.index_select(0, indices)


def _condition_names(sample_masks, missing_modality):
    configured = missing_modality.get("training_masks", [])
    lookup = {tuple(mask["values"]): mask["name"] for mask in configured}
    return [lookup.get(tuple(int(value) for value in row.tolist()), "all") for row in sample_masks]


def _legacy_validation_mask(args):
    dc = getattr(args, "drop_channel", -1)
    if dc is None or dc < 0:
        return None
    mask = [1] * getattr(args, "in_channels", 4)
    mask[dc] = 0
    return mask


def _specialist_enabled(args):
    return bool(getattr(args, "specialist", {}).get("enabled", False))


def _assert_specialist_tensor(data, args):
    if not _specialist_enabled(args):
        return
    if data.ndim != 5 or data.shape[1] != 3:
        raise RuntimeError(
            f"3-channel specialist expects [B, 3, D, H, W], got {tuple(data.shape)}"
        )
    specialist = getattr(args, "specialist", {})
    source_modalities = ["t1n", "t1c", "t2w", "t2f"]
    input_modalities = specialist.get("input_modalities", [])
    excluded = [name for name in source_modalities if name not in input_modalities]
    expected_modalities = [name for name in source_modalities if name not in excluded]
    declared_excluded = specialist.get("excluded_modality")
    if (
        len(excluded) != 1
        or input_modalities != expected_modalities
        or (declared_excluded is not None and declared_excluded != excluded[0])
    ):
        raise RuntimeError(
            f"Invalid specialist channel order/exclusion: inputs={input_modalities}, "
            f"excluded={declared_excluded}"
        )


def _assert_specialist_output(logits, args):
    if _specialist_enabled(args) and (logits.ndim != 5 or logits.shape[1] != 3):
        raise RuntimeError(
            f"3-channel specialist expects three segmentation outputs, got {tuple(logits.shape)}"
        )


def _diagnostic_parameter_groups(model):
    """Group major modules without changing optimizer ownership or model structure."""
    groups = {
        "encoder": [],
        "segmentation_decoder": [],
        "segmentation_head": [],
        "reconstruction_decoder": [],
        "refinement": [],
    }
    for name, parameter in model.named_parameters():
        normalized = name.removeprefix("module.")
        if normalized.startswith(("swinViT.", "encoder1.", "encoder2.", "encoder3.", "encoder4.", "encoder10.")):
            groups["encoder"].append((normalized, parameter))
        elif normalized.startswith(("decoder1.", "decoder2.", "decoder3.", "decoder4.", "decoder5.")):
            groups["segmentation_decoder"].append((normalized, parameter))
        elif normalized.startswith("out."):
            groups["segmentation_head"].append((normalized, parameter))
        elif normalized.startswith(("t1c_decoder", "t1c_out_")):
            groups["reconstruction_decoder"].append((normalized, parameter))
        elif normalized.startswith("refinement_"):
            groups["refinement"].append((normalized, parameter))
    return groups


def _gradient_group_norms(groups):
    norms = {}
    for name, parameters in groups.items():
        squared = sum(
            float(parameter.grad.detach().float().square().sum().item())
            for _parameter_name, parameter in parameters
            if parameter.grad is not None
        )
        norms[name] = squared ** 0.5 if parameters else None
    return norms


def _sample_parameter_groups(groups, sample_size=4096):
    return {
        group: {
            name: parameter.detach().flatten()[:sample_size].float().cpu().clone()
            for name, parameter in parameters
        }
        for group, parameters in groups.items()
        if parameters
    }


def _relative_group_updates(groups, before, sample_size=4096):
    updates = {}
    for group, snapshots in before.items():
        current = dict(groups[group])
        delta_squared = 0.0
        baseline_squared = 0.0
        for name, old_value in snapshots.items():
            new_value = current[name].detach().flatten()[:sample_size].float().cpu()
            delta_squared += float((new_value - old_value).square().sum().item())
            baseline_squared += float(old_value.square().sum().item())
        updates[group] = delta_squared ** 0.5 / (baseline_squared ** 0.5 + 1e-12)
    return updates


def train_epoch(model, loader, optimizer, scaler, epoch, loss_func, args, teacher=None):
    model.train()
    if teacher is not None:
        teacher.eval()
    start_time = time.time()
    run_loss = AverageMeter()
    run_seg_loss = AverageMeter()
    run_kd_loss = AverageMeter()
    run_weighted_kd_loss = AverageMeter()
    run_feature_kd_loss = AverageMeter()
    run_weighted_feature_kd_loss = AverageMeter()
    run_delta_loss = AverageMeter()
    run_weighted_delta_loss = AverageMeter()
    run_presence_loss = AverageMeter()
    run_presence_et_accuracy = AverageMeter()
    run_presence_tc_accuracy = AverageMeter()
    run_coarse_seg_loss = AverageMeter()
    run_refine_loss = AverageMeter()
    run_reconstruction_loss = AverageMeter()
    run_weighted_refine_loss = AverageMeter()
    run_weighted_reconstruction_loss = AverageMeter()
    run_scale_delta_losses = {scale: AverageMeter() for scale in ("24", "48", "96")}
    run_scale_weighted_losses = {scale: AverageMeter() for scale in ("24", "48", "96")}
    run_zero_losses = {scale: AverageMeter() for scale in ("24", "48", "96")}
    run_relative_reductions = {scale: AverageMeter() for scale in ("24", "48", "96")}
    run_kd_regions = {name: AverageMeter() for name in ("et", "tc", "wt")}
    kd_batches = 0
    teacher_calls = 0
    compensator_gradient_batches = 0
    correction_gradient_batches = 0
    student_feature_shape = None
    teacher_feature_shape = None
    trainable_parameter_count = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    kd_config = getattr(args, "knowledge_distillation", {"enabled": False})
    kd_enabled = kd_config.get("enabled", False)
    feature_kd_config = getattr(args, "feature_kd", {"enabled": False})
    feature_kd_enabled = feature_kd_config.get("enabled", False)
    compensation_config = getattr(args, "feature_compensation", {"enabled": False})
    compensation_enabled = compensation_config.get("enabled", False)
    multi_config = getattr(args, "multi_scale_compensation", {"enabled": False})
    multi_enabled = multi_config.get("enabled", False)
    cross_config = getattr(args, "cross_scale_compensation", {"enabled": False})
    cross_enabled = cross_config.get("enabled", False)
    cross_segmentation_only = cross_enabled and cross_config.get(
        "mode", "residual_distillation"
    ) == "segmentation_only"
    b6_config = getattr(args, "b6", {"enabled": False})
    b6_enabled = b6_config.get("enabled", False)
    presence_config = getattr(args, "lesion_presence", {"enabled": False})
    presence_enabled = presence_config.get("enabled", False)
    recon_refine_config = getattr(args, "t1c_recon_refine", {"enabled": False})
    recon_refine_enabled = recon_refine_config.get("enabled", False)
    reconstruction_enabled = recon_refine_enabled and recon_refine_config.get(
        "enable_t1c_reconstruction", False
    )
    refinement_enabled = recon_refine_enabled and recon_refine_config.get(
        "enable_refinement", False
    )
    freeze_pretrained_specialist = recon_refine_enabled and recon_refine_config.get(
        "freeze_pretrained_specialist", False
    )
    if freeze_pretrained_specialist:
        unwrapped_model = model.module if hasattr(model, "module") else model
        for module_name in (
            "swinViT",
            "encoder1",
            "encoder2",
            "encoder3",
            "encoder4",
            "encoder10",
            "decoder1",
            "decoder2",
            "decoder3",
            "decoder4",
            "decoder5",
            "out",
        ):
            getattr(unwrapped_model, module_name).eval()
    debug_config = getattr(args, "debug", {})
    diagnostic_groups = _diagnostic_parameter_groups(model) if recon_refine_enabled else {}
    parameter_snapshot = (
        _sample_parameter_groups(diagnostic_groups)
        if debug_config.get("debug_parameter_updates", False)
        else None
    )
    gradient_norms = None
    frozen_update_snapshot = None
    if freeze_pretrained_specialist and not getattr(args, "_frozen_update_verified", False):
        frozen_update_snapshot = _sample_parameter_groups(
            {
                name: diagnostic_groups[name]
                for name in ("encoder", "segmentation_decoder", "segmentation_head")
            }
        )
    b6_batches = 0
    run_b6_dice = AverageMeter()
    run_b6_bce = AverageMeter()
    run_b6_delta_reg = AverageMeter()
    if sum(bool(value) for value in (
        kd_enabled, feature_kd_enabled, compensation_enabled, multi_enabled, cross_enabled, b6_enabled
    )) > 1:
        raise ValueError("Output KD, feature KD, B4c, B5, cross-scale compensation, and B6a are mutually exclusive")
    teacher_required = (
        kd_enabled
        or feature_kd_enabled
        or compensation_enabled
        or multi_enabled
        or (cross_enabled and not cross_segmentation_only)
    )
    if teacher_required and teacher is None:
        raise ValueError("Knowledge distillation is enabled but no teacher was provided")
    teacher_parameter_versions = (
        [parameter._version for parameter in teacher.parameters()] if teacher is not None else []
    )
    mask_counts = {mask["name"]: 0 for mask in getattr(args, "missing_modality", {}).get("training_masks", [])}
    tumor_sampling = getattr(args, "sampling", {}).get("strategy") == "tumor_aware"
    crop_counts = None
    ettc_sampling = getattr(args, "crop_sampling", {}).get("enabled", False)
    ettc_requested_counts = {name: 0 for name in ("et", "tc_non_et", "background")}
    ettc_actual_counts = {name: 0 for name in ("et", "tc_non_et", "background")}
    fallback_transition_counts = {
        name: 0
        for name in (
            "et_to_tc_non_et",
            "et_to_background",
            "tc_non_et_to_et",
            "tc_non_et_to_background",
        )
    }
    for idx, batch_data in enumerate(loader):
        if isinstance(batch_data, list):
            data, target = batch_data
        else:
            data, target = batch_data["image"], batch_data["label"]
            if ettc_sampling:
                requested_categories = batch_data["crop_requested_category"]
                actual_categories = batch_data["crop_category"]
                transitions = batch_data["crop_fallback_transition"]
                if isinstance(requested_categories, str):
                    requested_categories = [requested_categories]
                    actual_categories = [actual_categories]
                    transitions = [transitions]
                if not bool(torch.as_tensor(batch_data["crop_center_sanity_ok"]).all()):
                    raise RuntimeError("ET/TC-aware crop-center sanity check failed")
                for requested, actual, transition in zip(
                    requested_categories, actual_categories, transitions
                ):
                    ettc_requested_counts[requested] += 1
                    ettc_actual_counts[actual] += 1
                    if transition != "none":
                        fallback_transition_counts[transition] += 1
        t1c_target = batch_data.get("t1c_target") if isinstance(batch_data, dict) else None
        x_full, target = data.cuda(args.rank), target.cuda(args.rank)
        if reconstruction_enabled:
            if t1c_target is None:
                raise RuntimeError("T1c reconstruction training requires batch['t1c_target']")
            t1c_target = t1c_target.cuda(args.rank)
        _assert_specialist_tensor(x_full, args)
        if tumor_sampling:
            batch_crop_counts = torch.stack(
                [
                    target.ne(0).flatten(1).any(dim=1).sum(),
                    target[:, 0].ne(0).flatten(1).any(dim=1).sum(),
                    target[:, 1].ne(0).flatten(1).any(dim=1).sum(),
                    target[:, 2].ne(0).flatten(1).any(dim=1).sum(),
                ]
            ).to(dtype=torch.long)
            crop_counts = batch_crop_counts if crop_counts is None else crop_counts + batch_crop_counts
        # DataLoader collation marks MONAI tensors as batched. B4a's batch
        # selection then asks MetaTensor to decollate advanced-index metadata,
        # which can fail. Transforms are complete here and KD does not consume
        # spatial metadata, so unwrap only the KD path; legacy runs are untouched.
        if (kd_enabled or feature_kd_enabled or compensation_enabled or multi_enabled or cross_enabled or b6_enabled or presence_enabled or recon_refine_enabled) and isinstance(x_full, MetaTensor):
            x_full = x_full.as_tensor()
        if (kd_enabled or feature_kd_enabled or compensation_enabled or multi_enabled or cross_enabled or b6_enabled or presence_enabled or recon_refine_enabled) and isinstance(target, MetaTensor):
            target = target.as_tensor()
        if reconstruction_enabled and isinstance(t1c_target, MetaTensor):
            t1c_target = t1c_target.as_tensor()
        data, batch_mask_counts, sample_masks = apply_random_modality_mask(
            x_full, getattr(args, "missing_modality", {"enabled": False}), return_mask=True
        )
        if feature_kd_enabled or compensation_enabled or multi_enabled or cross_enabled or b6_enabled:
            # B4b/B4c explicitly derive both views from this one post-transform
            # tensor: clone for the student, then mask only that clone.
            data = x_full.clone()
            data.mul_(sample_masks.view(data.shape[0], data.shape[1], 1, 1, 1))
        condition_names = _condition_names(sample_masks, getattr(args, "missing_modality", {}))
        for name, count in batch_mask_counts.items():
            mask_counts[name] += count
        for param in model.parameters():
            param.grad = None
        with autocast(enabled=args.amp):
            kd_active = (
                sample_masks.eq(sample_masks.new_tensor([1, 0, 1, 1])).all(dim=1)
                if sample_masks.shape[1] == 4
                else torch.zeros(sample_masks.shape[0], dtype=torch.bool, device=sample_masks.device)
            )
            compensation_state = None
            correction_state = None
            presence_logits = None
            recon_refine_outputs = None
            if recon_refine_enabled:
                recon_refine_outputs = model(data, return_aux=True)
                logits = recon_refine_outputs["final_logits"]
            elif presence_enabled:
                logits, presence_logits = model(data, return_presence=True)
            elif b6_enabled and kd_active.any():
                logits, correction_state = model(
                    data, modality_mask=sample_masks, return_correction=True
                )
            elif (compensation_enabled or multi_enabled or cross_enabled) and kd_active.any():
                logits, compensation_state = model(
                    data, modality_mask=sample_masks, return_compensation=True
                )
            elif feature_kd_enabled and kd_active.any():
                logits, student_feature = forward_with_deepest_feature(
                    model, data, modality_mask=sample_masks
                )
            elif supports_modality_mask(model):
                logits = model(data, modality_mask=sample_masks)
            else:
                logits = model(data)
            _assert_specialist_output(logits, args)
            coarse_seg_loss = logits.new_zeros(())
            refine_loss = logits.new_zeros(())
            reconstruction_loss = logits.new_zeros(())
            if recon_refine_enabled:
                coarse_seg_loss = loss_func(recon_refine_outputs["coarse_logits"], target)
                if refinement_enabled:
                    refine_loss = loss_func(
                        recon_refine_outputs["refined_tc_et_logits"], target[:, (0, 2)]
                    )
                if reconstruction_enabled:
                    reconstructions = recon_refine_outputs["t1c_reconstructions"]
                    if recon_refine_config.get("reconstruction_deep_supervision", True):
                        reconstruction_weights = recon_refine_config["reconstruction_loss_weights"]
                        for scale in ("low", "mid", "full"):
                            prediction = reconstructions[scale]
                            resized_target = F.interpolate(
                                t1c_target,
                                size=prediction.shape[2:],
                                mode="trilinear",
                                align_corners=False,
                            )
                            reconstruction_loss = reconstruction_loss + float(
                                reconstruction_weights[scale]
                            ) * F.l1_loss(prediction, resized_target)
                    else:
                        reconstruction_loss = F.l1_loss(reconstructions["full"], t1c_target)
                weighted_refine_loss = float(recon_refine_config["lambda_refine"]) * refine_loss
                weighted_reconstruction_loss = (
                    float(recon_refine_config["lambda_recon"]) * reconstruction_loss
                )
                segmentation_loss = coarse_seg_loss
                if freeze_pretrained_specialist:
                    loss = weighted_refine_loss + weighted_reconstruction_loss
                else:
                    loss = coarse_seg_loss + weighted_refine_loss + weighted_reconstruction_loss
            elif b6_enabled:
                if not kd_active.all() or correction_state is None:
                    raise RuntimeError("B6a training batches must be 100% exact no-T1c")
                segmentation_loss, b6_losses = b6_segmentation_loss(
                    logits,
                    target,
                    correction_state["delta_logits"],
                    loss_func,
                    bce_weight=b6_config.get("bce_weight", 0.5),
                    delta_reg_weight=b6_config.get("delta_reg_weight", 1e-4),
                )
                b6_batches += 1
            else:
                segmentation_loss = loss_func(logits, target)
            if not recon_refine_enabled:
                loss = segmentation_loss
            presence_loss = logits.new_zeros(())
            presence_correct = None
            if presence_enabled:
                presence_targets = torch.stack(
                    (
                        target[:, _REGION_CHANNELS["et"]].flatten(1).any(dim=1),
                        target[:, _REGION_CHANNELS["tc"]].flatten(1).any(dim=1),
                    ),
                    dim=1,
                ).to(dtype=presence_logits.dtype)
                if torch.any(presence_targets[:, 0] > presence_targets[:, 1]):
                    raise RuntimeError("Invalid crop presence target [ET=1, TC=0]")
                presence_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    presence_logits, presence_targets
                )
                loss = segmentation_loss + float(presence_config["loss_weight"]) * presence_loss
                presence_correct = presence_logits.ge(0).eq(presence_targets.bool())
            kd_loss = logits.new_zeros(())
            weighted_kd_loss = logits.new_zeros(())
            feat_loss = logits.new_zeros(())
            weighted_feat_loss = logits.new_zeros(())
            delta_loss = logits.new_zeros(())
            weighted_delta_loss = logits.new_zeros(())
            scale_delta_losses = {scale: logits.new_zeros(()) for scale in ("24", "48", "96")}
            scale_weighted_contributions = {
                scale: logits.new_zeros(()) for scale in ("24", "48", "96")
            }
            zero_losses = {scale: logits.new_zeros(()) for scale in ("24", "48", "96")}
            relative_reductions = {scale: logits.new_zeros(()) for scale in ("24", "48", "96")}
            kd_region_losses = {name: logits.new_zeros(()) for name in ("et", "tc", "wt")}
            if kd_enabled and kd_active.any():
                kd_indices = torch.nonzero(kd_active, as_tuple=False).flatten()
                student_input = _select_active_samples(data, kd_indices)
                teacher_input = _select_active_samples(x_full, kd_indices)
                if torch.count_nonzero(student_input[:, 1]).item() != 0:
                    raise RuntimeError("Missing-T1c student input is not exactly zero")
                if teacher_input.shape != student_input.shape:
                    raise RuntimeError("Teacher/student crops are not spatially aligned")
                with torch.no_grad():
                    teacher_logits = teacher(teacher_input)
                teacher_calls += 1
                kd_batches += 1
                kd_loss, kd_region_losses = output_kd_loss(
                    logits.index_select(0, kd_indices), teacher_logits, kd_config["region_weights"]
                )
                weighted_kd_loss = float(kd_config["lambda_kd"]) * kd_loss
                loss = segmentation_loss + weighted_kd_loss
            elif feature_kd_enabled and kd_active.any():
                kd_indices = torch.nonzero(kd_active, as_tuple=False).flatten()
                student_input = data.index_select(0, kd_indices)
                teacher_input = x_full.index_select(0, kd_indices)
                if torch.count_nonzero(student_input[:, 1]).item() != 0:
                    raise RuntimeError("Missing-T1c student input is not exactly zero")
                if teacher_input.shape != student_input.shape:
                    raise RuntimeError("Teacher/student crops are not spatially aligned")
                expected_student_input = teacher_input.clone()
                expected_student_input[:, 1] = 0
                if not torch.equal(student_input, expected_student_input):
                    raise RuntimeError(
                        "Student and teacher must share one augmented crop and differ only by zeroed T1c"
                    )
                with torch.no_grad():
                    _teacher_logits, teacher_feature = forward_with_deepest_feature(teacher, teacher_input)
                teacher_calls += 1
                kd_batches += 1
                selected_student_feature = student_feature.index_select(0, kd_indices)
                if teacher.training:
                    raise RuntimeError("Feature-KD teacher must remain in eval mode")
                if teacher_feature.requires_grad:
                    raise RuntimeError("Feature-KD teacher feature must not require gradients")
                if not selected_student_feature.requires_grad:
                    raise RuntimeError("Feature-KD student feature must require gradients")
                if selected_student_feature.shape != teacher_feature.shape:
                    raise RuntimeError(
                        "Feature-KD shape mismatch: student={} teacher={}".format(
                            tuple(selected_student_feature.shape), tuple(teacher_feature.shape)
                        )
                    )
                student_feature_shape = tuple(selected_student_feature.shape)
                teacher_feature_shape = tuple(teacher_feature.shape)
                feat_loss = feature_kd_loss(selected_student_feature, teacher_feature)
                weighted_feat_loss = float(feature_kd_config["lambda_feat"]) * feat_loss
                loss = segmentation_loss + weighted_feat_loss
            elif compensation_enabled and kd_active.any():
                kd_indices = torch.nonzero(kd_active, as_tuple=False).flatten()
                student_input = data.index_select(0, kd_indices)
                teacher_input = x_full.index_select(0, kd_indices)
                if torch.count_nonzero(student_input[:, 1]).item() != 0:
                    raise RuntimeError("Missing-T1c student input is not exactly zero")
                expected_student_input = teacher_input.clone()
                expected_student_input[:, 1] = 0
                if not torch.equal(student_input, expected_student_input):
                    raise RuntimeError(
                        "Student and teacher must share one augmented crop and differ only by zeroed T1c"
                    )
                if compensation_state is None:
                    raise RuntimeError("B4c compensation state was not returned for a no-T1c batch")
                with torch.no_grad():
                    _teacher_logits, teacher_feature = forward_with_deepest_feature(
                        teacher, teacher_input
                    )
                teacher_calls += 1
                kd_batches += 1
                student_feature = compensation_state["student_feature"].index_select(0, kd_indices)
                delta_pred = compensation_state["delta_pred"].index_select(0, kd_indices)
                compensated_feature = compensation_state["compensated_feature"].index_select(
                    0, kd_indices
                )
                decoder5_input = compensation_state["decoder5_input"].index_select(0, kd_indices)
                if teacher.training or teacher_feature.requires_grad:
                    raise RuntimeError("B4c teacher must be frozen and remain in eval mode")
                if not student_feature.requires_grad or not compensated_feature.requires_grad:
                    raise RuntimeError("B4c student and compensated features must retain gradients")
                if not torch.equal(compensated_feature, decoder5_input):
                    raise RuntimeError("B4c Fcomp was not passed to decoder5")
                delta_loss, delta_target = residual_prediction_loss(
                    delta_pred, teacher_feature, student_feature
                )
                if delta_target.requires_grad:
                    raise RuntimeError("B4c delta target must be detached")
                weighted_delta_loss = float(compensation_config["lambda_delta"]) * delta_loss
                loss = segmentation_loss + weighted_delta_loss
                student_feature_shape = tuple(student_feature.shape)
                teacher_feature_shape = tuple(teacher_feature.shape)
            elif multi_enabled and kd_active.any():
                kd_indices = torch.nonzero(kd_active, as_tuple=False).flatten()
                student_input = _select_active_samples(data, kd_indices)
                teacher_input = _select_active_samples(x_full, kd_indices)
                if torch.count_nonzero(student_input[:, 1]).item() != 0:
                    raise RuntimeError("Missing-T1c student input is not exactly zero")
                if teacher_input.shape != student_input.shape or not all(
                    torch.equal(student_input[:, channel], teacher_input[:, channel])
                    for channel in (0, 2, 3)
                ):
                    raise RuntimeError(
                        "Student and teacher must share one augmented crop and differ only by zeroed T1c"
                    )
                if compensation_state is None:
                    raise RuntimeError("B5 compensation state was not returned for a no-T1c batch")
                with torch.no_grad():
                    _teacher_logits, teacher_features = forward_with_high_resolution_features(
                        teacher, teacher_input
                    )
                teacher_calls += 1
                kd_batches += 1
                if teacher.training or any(value.requires_grad for value in teacher_features.values()):
                    raise RuntimeError("B5 teacher must be frozen and remain in eval mode")
                student_shapes = {}
                teacher_shapes = {}
                for scale in ("24", "48", "96"):
                    student_feature = _select_active_samples(
                        compensation_state["student_features"][scale], kd_indices
                    )
                    delta_pred = _select_active_samples(
                        compensation_state["delta_preds"][scale], kd_indices
                    )
                    compensated = _select_active_samples(
                        compensation_state["compensated_features"][scale], kd_indices
                    )
                    teacher_feature = teacher_features[scale]
                    if not student_feature.requires_grad or not compensated.requires_grad:
                        raise RuntimeError(f"B5 scale {scale} student feature lost its gradient")
                    if (
                        compensation_state["compensated_features"][scale]
                        is not compensation_state["decoder_skips"][scale]
                    ):
                        raise RuntimeError(f"B5 scale {scale} compensated skip was not used")
                    scale_loss, delta_target = residual_prediction_loss(
                        delta_pred, teacher_feature, student_feature
                    )
                    if delta_target.requires_grad:
                        raise RuntimeError(f"B5 scale {scale} target must be detached")
                    weight = float(multi_config["scales"][f"scale_{scale}"]["weight"])
                    scale_delta_losses[scale] = scale_loss
                    scale_weighted_contributions[scale] = weight * scale_loss
                    student_shapes[scale] = tuple(student_feature.shape)
                    teacher_shapes[scale] = tuple(teacher_feature.shape)
                delta_loss = sum(scale_weighted_contributions.values())
                weighted_delta_loss = float(multi_config["lambda_delta"]) * delta_loss
                loss = segmentation_loss + weighted_delta_loss
                student_feature_shape = student_shapes
                teacher_feature_shape = teacher_shapes
            elif cross_segmentation_only and kd_active.any():
                if torch.count_nonzero(data[kd_active, 1]).item() != 0:
                    raise RuntimeError("Missing-T1c student input is not exactly zero")
                if compensation_state is None:
                    raise RuntimeError("Cross-scale compensation state was not returned")
                # Keep the frozen decoder in the graph: loss remains exactly
                # L_seg while gradients flow back into the compensator.
                kd_batches += 1
            elif cross_enabled and kd_active.any():
                kd_indices = torch.nonzero(kd_active, as_tuple=False).flatten()
                student_input = _select_active_samples(data, kd_indices)
                teacher_input = _select_active_samples(x_full, kd_indices)
                if torch.count_nonzero(student_input[:, 1]).item() != 0:
                    raise RuntimeError("Missing-T1c student input is not exactly zero")
                if teacher_input.shape != student_input.shape or not all(
                    torch.equal(student_input[:, channel], teacher_input[:, channel])
                    for channel in (0, 2, 3)
                ):
                    raise RuntimeError(
                        "Student and teacher must share one augmented crop and differ only by zeroed T1c"
                    )
                if compensation_state is None:
                    raise RuntimeError("Cross-scale compensation state was not returned")
                with torch.no_grad():
                    _teacher_logits, teacher_features = forward_with_high_resolution_features(
                        teacher, teacher_input
                    )
                del _teacher_logits
                teacher_calls += 1
                kd_batches += 1
                if teacher.training or any(value.requires_grad for value in teacher_features.values()):
                    raise RuntimeError("Cross-scale teacher must be frozen and remain in eval mode")
                student_shapes = {}
                teacher_shapes = {}
                weights = cross_config["residual_weights"]
                for scale in ("24", "48", "96"):
                    student_feature = _select_active_samples(
                        compensation_state["student_features"][scale], kd_indices
                    )
                    delta_pred = _select_active_samples(
                        compensation_state["delta_preds"][scale], kd_indices
                    )
                    compensated = _select_active_samples(
                        compensation_state["compensated_features"][scale], kd_indices
                    )
                    teacher_feature = teacher_features[scale]
                    if student_feature.requires_grad:
                        raise RuntimeError(f"Frozen student scale {scale} unexpectedly requires gradients")
                    if not compensated.requires_grad:
                        raise RuntimeError(f"Compensated scale {scale} must retain gradients")
                    if compensation_state["compensated_features"][scale] is not compensation_state["decoder_skips"][scale]:
                        raise RuntimeError(f"Cross-scale {scale} compensated skip was not used")
                    scale_loss, delta_target = residual_prediction_loss(
                        delta_pred, teacher_feature, student_feature
                    )
                    weight = float(weights.get(int(scale), weights.get(scale)))
                    scale_delta_losses[scale] = scale_loss
                    scale_weighted_contributions[scale] = weight * scale_loss
                    with torch.no_grad():
                        zero_loss = torch.mean(torch.abs(teacher_feature - student_feature))
                        zero_losses[scale] = zero_loss
                        relative_reductions[scale] = 1.0 - scale_loss.detach() / (zero_loss + 1e-8)
                    student_shapes[scale] = tuple(student_feature.shape)
                    teacher_shapes[scale] = tuple(teacher_feature.shape)
                    del teacher_features[scale]
                delta_loss = sum(scale_weighted_contributions.values())
                weighted_delta_loss = float(cross_config["lambda_delta"]) * delta_loss
                loss = segmentation_loss + weighted_delta_loss
                student_feature_shape = student_shapes
                teacher_feature_shape = teacher_shapes
        if (
            freeze_pretrained_specialist
            and recon_refine_config.get("use_reconstruction_features_for_refinement", False)
            and not getattr(args, "_reconstruction_refinement_path_verified", False)
        ):
            reconstruction_parameters = [
                parameter
                for _name, parameter in diagnostic_groups["reconstruction_decoder"]
                if parameter.requires_grad
            ]
            refinement_to_reconstruction_grads = torch.autograd.grad(
                weighted_refine_loss,
                reconstruction_parameters,
                retain_graph=True,
                allow_unused=True,
            )
            if not any(gradient is not None for gradient in refinement_to_reconstruction_grads):
                raise RuntimeError(
                    "Refinement loss does not reach the reconstruction decoder feature path"
                )
            if args.rank == 0:
                print("Refinement-to-reconstruction gradient path: VERIFIED")
            args._reconstruction_refinement_path_verified = True
        if args.amp:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        if (
            recon_refine_enabled
            and debug_config.get("debug_gradients", False)
            and gradient_norms is None
        ):
            if args.amp:
                scaler.unscale_(optimizer)
            gradient_norms = _gradient_group_norms(diagnostic_groups)
        if freeze_pretrained_specialist and not getattr(
            args, "_frozen_gradient_verified", False
        ):
            frozen_groups = ("encoder", "segmentation_decoder", "segmentation_head")
            for group in frozen_groups:
                if any(parameter.grad is not None for _name, parameter in diagnostic_groups[group]):
                    raise RuntimeError(f"Frozen specialist group '{group}' received gradients")
            active_groups = []
            if reconstruction_enabled:
                active_groups.append("reconstruction_decoder")
            if refinement_enabled:
                active_groups.append("refinement")
            for active_group in active_groups:
                if not any(
                    parameter.grad is not None
                    for _name, parameter in diagnostic_groups[active_group]
                ):
                    raise RuntimeError(f"Trainable group '{active_group}' received no gradients")
            if args.rank == 0:
                print("Frozen-gradient verification:")
                for group in frozen_groups:
                    print(f"  {group}: OK (no gradients)")
                for group in ("reconstruction_decoder", "refinement"):
                    if group in active_groups:
                        print(f"  {group}: gradients present")
                    else:
                        print(f"  {group}: disabled")
            args._frozen_gradient_verified = True
        if cross_segmentation_only and kd_active.any():
            unwrapped = model.module if hasattr(model, "module") else model
            compensator_ids = {
                id(parameter) for parameter in unwrapped.cross_scale_compensator.parameters()
            }
            if any(
                parameter.grad is not None and id(parameter) not in compensator_ids
                for parameter in model.parameters()
            ):
                raise RuntimeError("Frozen B1 parameters received gradients")
            if any(
                parameter.grad is not None and torch.count_nonzero(parameter.grad).item() > 0
                for parameter in unwrapped.cross_scale_compensator.parameters()
            ):
                compensator_gradient_batches += 1
        if b6_enabled:
            unwrapped = model.module if hasattr(model, "module") else model
            correction_ids = {id(parameter) for parameter in unwrapped.correction_head.parameters()}
            if any(
                parameter.grad is not None and id(parameter) not in correction_ids
                for parameter in model.parameters()
            ):
                raise RuntimeError("Frozen B1 parameters received gradients")
            if any(parameter.grad is not None for parameter in unwrapped.correction_head.parameters()):
                correction_gradient_batches += 1
        if args.amp:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        if args.distributed:
            loss_list = distributed_all_gather([loss], out_numpy=True, is_valid=idx < loader.sampler.valid_length)
            run_loss.update(
                np.mean(np.mean(np.stack(loss_list, axis=0), axis=0), axis=0), n=args.batch_size * args.world_size
            )
        else:
            run_loss.update(loss.item(), n=args.batch_size)
        run_seg_loss.update(segmentation_loss.item(), n=data.shape[0])
        if recon_refine_enabled:
            run_coarse_seg_loss.update(coarse_seg_loss.item(), n=data.shape[0])
            if refinement_enabled:
                run_refine_loss.update(refine_loss.item(), n=data.shape[0])
                run_weighted_refine_loss.update(weighted_refine_loss.item(), n=data.shape[0])
            if reconstruction_enabled:
                run_reconstruction_loss.update(reconstruction_loss.item(), n=data.shape[0])
                run_weighted_reconstruction_loss.update(
                    weighted_reconstruction_loss.item(), n=data.shape[0]
                )
        if presence_enabled:
            run_presence_loss.update(presence_loss.item(), n=data.shape[0])
            run_presence_et_accuracy.update(
                presence_correct[:, 0].float().mean().item(), n=data.shape[0]
            )
            run_presence_tc_accuracy.update(
                presence_correct[:, 1].float().mean().item(), n=data.shape[0]
            )
        if b6_enabled:
            run_b6_dice.update(b6_losses["dice"].item(), n=data.shape[0])
            run_b6_bce.update(b6_losses["bce"].item(), n=data.shape[0])
            run_b6_delta_reg.update(b6_losses["delta_regularization"].item(), n=data.shape[0])
        if kd_enabled and kd_active.any():
            active_samples = int(kd_active.sum().item())
            run_kd_loss.update(kd_loss.item(), n=active_samples)
            run_weighted_kd_loss.update(weighted_kd_loss.item(), n=active_samples)
            for name, value in kd_region_losses.items():
                run_kd_regions[name].update(value.item(), n=active_samples)
        if feature_kd_enabled and kd_active.any():
            active_samples = int(kd_active.sum().item())
            run_feature_kd_loss.update(feat_loss.item(), n=active_samples)
            run_weighted_feature_kd_loss.update(weighted_feat_loss.item(), n=active_samples)
        if (
            compensation_enabled
            or multi_enabled
            or (cross_enabled and not cross_segmentation_only)
        ) and kd_active.any():
            active_samples = int(kd_active.sum().item())
            run_delta_loss.update(delta_loss.item(), n=active_samples)
            run_weighted_delta_loss.update(weighted_delta_loss.item(), n=active_samples)
            if multi_enabled or cross_enabled:
                for scale, value in scale_delta_losses.items():
                    run_scale_delta_losses[scale].update(value.item(), n=active_samples)
                    run_scale_weighted_losses[scale].update(
                        scale_weighted_contributions[scale].item(), n=active_samples
                    )
            if cross_enabled and not cross_segmentation_only:
                for scale in ("24", "48", "96"):
                    run_zero_losses[scale].update(zero_losses[scale].item(), n=active_samples)
                    run_relative_reductions[scale].update(
                        relative_reductions[scale].item(), n=active_samples
                    )
        if args.rank == 0:
            if getattr(args, "finetune", {}).get("enabled", False) or b6_enabled or recon_refine_enabled:
                fields = [
                    "Epoch {}/{} {}/{}".format(epoch, args.max_epochs, idx, len(loader)),
                    "seg_loss: {:.4f}".format(segmentation_loss.item()),
                    "condition: {}".format(",".join(condition_names)),
                ]
                if kd_enabled:
                    fields.extend(
                        [
                            "kd_active: {}".format(bool(kd_active.any())),
                            "kd_et: {:.4f}".format(kd_region_losses["et"].item()),
                            "kd_tc: {:.4f}".format(kd_region_losses["tc"].item()),
                            "kd_wt: {:.4f}".format(kd_region_losses["wt"].item()),
                            "kd_loss: {:.4f}".format(kd_loss.item()),
                            "weighted_kd_loss: {:.4f}".format(weighted_kd_loss.item()),
                        ]
                    )
                if feature_kd_enabled:
                    fields.extend(
                        [
                            "feature_kd_active: {}".format(bool(kd_active.any())),
                            "feature_kd_loss: {:.4f}".format(feat_loss.item()),
                            "weighted_feature_kd_loss: {:.4f}".format(weighted_feat_loss.item()),
                        ]
                    )
                if compensation_enabled:
                    fields.extend(
                        [
                            "feature_compensation_active: {}".format(bool(kd_active.any())),
                            "delta_loss: {:.4f}".format(delta_loss.item()),
                            "weighted_delta_loss: {:.4f}".format(weighted_delta_loss.item()),
                        ]
                    )
                if multi_enabled:
                    fields.extend(
                        [
                            "b5_active: {}".format(bool(kd_active.any())),
                            "L24: {:.4f}".format(scale_delta_losses["24"].item()),
                            "L48: {:.4f}".format(scale_delta_losses["48"].item()),
                            "L96: {:.4f}".format(scale_delta_losses["96"].item()),
                            "0.40*L24: {:.4f}".format(scale_weighted_contributions["24"].item()),
                            "0.26*L48: {:.4f}".format(scale_weighted_contributions["48"].item()),
                            "1.00*L96: {:.4f}".format(scale_weighted_contributions["96"].item()),
                            "L_delta: {:.4f}".format(delta_loss.item()),
                            "lambda_delta*L_delta: {:.4f}".format(weighted_delta_loss.item()),
                        ]
                    )
                if cross_enabled:
                    fields.append("cross_scale_active: {}".format(bool(kd_active.any())))
                    if cross_segmentation_only:
                        fields.append(
                            "trainable_parameters: {}".format(
                                sum(p.numel() for p in model.parameters() if p.requires_grad)
                            )
                        )
                    else:
                        fields.extend(
                            [
                            *[
                                "L{}: {:.4f}".format(scale, scale_delta_losses[scale].item())
                                for scale in ("24", "48", "96")
                            ],
                            *[
                                "weighted_L{}: {:.4f}".format(
                                    scale, scale_weighted_contributions[scale].item()
                                )
                                for scale in ("24", "48", "96")
                            ],
                            "L_delta: {:.4f}".format(delta_loss.item()),
                            "0.1*L_delta: {:.4f}".format(weighted_delta_loss.item()),
                            *[
                                "Lzero{}: {:.4f}".format(scale, zero_losses[scale].item())
                                for scale in ("24", "48", "96")
                            ],
                            *[
                                "relative_reduction{}: {:.4f}".format(
                                    scale, relative_reductions[scale].item()
                                )
                                for scale in ("24", "48", "96")
                            ],
                            ]
                        )
                if b6_enabled:
                    fields.extend(
                        [
                            "b6_dice_tc_et: {:.4f}".format(b6_losses["dice"].item()),
                            "b6_bce_tc_et: {:.4f}".format(b6_losses["bce"].item()),
                            "b6_delta_reg: {:.4f}".format(b6_losses["delta_regularization"].item()),
                        ]
                    )
                if presence_enabled:
                    fields.extend(
                        [
                            "presence_loss: {:.4f}".format(presence_loss.item()),
                            "ET_presence_acc: {:.4f}".format(
                                presence_correct[:, 0].float().mean().item()
                            ),
                            "TC_presence_acc: {:.4f}".format(
                                presence_correct[:, 1].float().mean().item()
                            ),
                        ]
                    )
                if recon_refine_enabled:
                    fields.append(
                        "coarse_seg_loss: {:.4f}{}".format(
                            coarse_seg_loss.item(),
                            " diagnostic_only" if freeze_pretrained_specialist else "",
                        )
                    )
                    if refinement_enabled:
                        fields.extend(
                            [
                                "refine_loss: {:.4f}".format(refine_loss.item()),
                                "weighted_refine_loss: {:.4f}".format(
                                    weighted_refine_loss.item()
                                ),
                            ]
                        )
                    else:
                        fields.append("refine_loss: disabled")
                        fields.append("weighted_refine_loss: disabled")
                    if reconstruction_enabled:
                        fields.extend(
                            [
                                "reconstruction_loss: {:.4f}".format(
                                    reconstruction_loss.item()
                                ),
                                "weighted_reconstruction_loss: {:.4f}".format(
                                    weighted_reconstruction_loss.item()
                                ),
                            ]
                        )
                    else:
                        fields.append("reconstruction_loss: disabled")
                        fields.append("weighted_reconstruction_loss: disabled")
                fields.extend(
                    [
                        "total_loss: {:.4f}".format(loss.item()),
                        "lr: {:.8g}".format(optimizer.param_groups[0]["lr"]),
                        "time {:.2f}s".format(time.time() - start_time),
                    ]
                )
                if getattr(args, "experiment_name", None) == "b1_t1c_focused_50_50":
                    fields.insert(-1, "trainable_parameters: {}".format(trainable_parameter_count))
                print(*fields)
            else:
                # Preserve the legacy B0/B1/B2/B3 console format.
                print(
                    "Epoch {}/{} {}/{}".format(epoch, args.max_epochs, idx, len(loader)),
                    "loss: {:.4f}".format(run_loss.avg),
                    "time {:.2f}s".format(time.time() - start_time),
                )
        start_time = time.time()
    for param in model.parameters():
        param.grad = None
    if getattr(args, "missing_modality", {}).get("enabled", False):
        names = [mask["name"] for mask in args.missing_modality["training_masks"]]
        count_tensor = torch.tensor([mask_counts[name] for name in names], device=data.device, dtype=torch.long)
        if args.distributed:
            torch.distributed.all_reduce(count_tensor, op=torch.distributed.ReduceOp.SUM)
        if args.rank == 0:
            total = count_tensor.sum().item()
            print("Training modality-mask distribution:")
            for name, count in zip(names, count_tensor.cpu().tolist()):
                percentage = 100.0 * count / total if total else 0.0
                print("  {:8s} count={:6d} ({:6.2f}%)".format(name, count, percentage))
    crop_diagnostics = {}
    if tumor_sampling and crop_counts is not None:
        if args.distributed:
            torch.distributed.all_reduce(crop_counts, op=torch.distributed.ReduceOp.SUM)
        crop_diagnostics = dict(
            zip(("any_foreground", "TC", "WT", "ET"), crop_counts.cpu().tolist())
        )
        if args.rank == 0:
            print("Tumor-aware training crop diagnostics:")
            print("  crops containing any foreground:", crop_diagnostics["any_foreground"])
            for region in ("TC", "WT", "ET"):
                print("  crops containing {}: {}".format(region, crop_diagnostics[region]))
    ettc_crop_diagnostics = {}
    if ettc_sampling:
        count_tensor = torch.tensor(
            [
                *[ettc_requested_counts[name] for name in ("et", "tc_non_et", "background")],
                *[ettc_actual_counts[name] for name in ("et", "tc_non_et", "background")],
                *[
                    fallback_transition_counts[name]
                    for name in (
                        "et_to_tc_non_et",
                        "et_to_background",
                        "tc_non_et_to_et",
                        "tc_non_et_to_background",
                    )
                ],
            ],
            device=data.device,
            dtype=torch.long,
        )
        if args.distributed:
            torch.distributed.all_reduce(count_tensor, op=torch.distributed.ReduceOp.SUM)
        counts = count_tensor.cpu().tolist()
        requested_counts = counts[:3]
        actual_counts = counts[3:6]
        transition_counts = counts[6:]
        total = sum(requested_counts)
        transition_names = (
            "et_to_tc_non_et",
            "et_to_background",
            "tc_non_et_to_et",
            "tc_non_et_to_background",
        )
        fallback_count = sum(transition_counts)
        ettc_crop_diagnostics = {
            **{
                f"{name}_requested": count
                for name, count in zip(("et", "tc_non_et", "background"), requested_counts)
            },
            **{
                f"{name}_actual": count
                for name, count in zip(("et", "tc_non_et", "background"), actual_counts)
            },
            "fallback_total": fallback_count,
            **dict(zip(transition_names, transition_counts)),
        }
        if args.rank == 0:
            print("Requested crop categories:")
            for name, count in zip(("et", "tc_non_et", "background"), requested_counts):
                fraction = count / total if total else 0.0
                print("  {:27s} count={:6d} fraction={:.4f}".format(f"{name}_requested", count, fraction))
            print("Actual crop categories after fallback:")
            for name, count in zip(("et", "tc_non_et", "background"), actual_counts):
                fraction = count / total if total else 0.0
                print("  {:27s} count={:6d} fraction={:.4f}".format(f"{name}_actual", count, fraction))
            print("Fallback counts:")
            print("  total fallback count:", fallback_count)
            fallback_labels = (
                "ET -> TC-non-ET fallback count",
                "ET -> background fallback count",
                "TC-non-ET -> ET fallback count",
                "TC-non-ET -> background fallback count",
            )
            for label, count in zip(fallback_labels, transition_counts):
                print("  {:39s} {:6d}".format(label + ":", count))
    if multi_enabled and args.rank == 0:
        print("B5 no-T1c epoch residual means:")
        for scale in ("24", "48", "96"):
            print("  L{}={:.6f}".format(scale, run_scale_delta_losses[scale].avg))
        print("  L_delta={:.6f}".format(run_delta_loss.avg))
    if cross_enabled and args.rank == 0:
        print("Frozen cross-scale no-T1c epoch means:")
        print("  segmentation_loss={:.6f}".format(run_seg_loss.avg))
        if not cross_segmentation_only:
            for scale in ("24", "48", "96"):
                print(
                    "  L{}={:.6f} weighted={:.6f} Lzero{}={:.6f} relative_reduction{}={:.6f}".format(
                        scale,
                        run_scale_delta_losses[scale].avg,
                        run_scale_weighted_losses[scale].avg,
                        scale,
                        run_zero_losses[scale].avg,
                        scale,
                        run_relative_reductions[scale].avg,
                    )
                )
            print("  L_delta={:.6f}".format(run_delta_loss.avg))
            print("  0.1*L_delta={:.6f}".format(run_weighted_delta_loss.avg))
        print("  total_loss={:.6f} lr={:.8g}".format(run_loss.avg, optimizer.param_groups[0]["lr"]))
    parameter_updates = None
    if parameter_snapshot is not None:
        parameter_updates = _relative_group_updates(diagnostic_groups, parameter_snapshot)
    if frozen_update_snapshot is not None:
        frozen_updates = _relative_group_updates(diagnostic_groups, frozen_update_snapshot)
        if any(value != 0.0 for value in frozen_updates.values()):
            raise RuntimeError(
                "Frozen specialist parameters changed: {}".format(frozen_updates)
            )
        if args.rank == 0:
            print("Frozen parameter update check: PASS")
        args._frozen_update_verified = True
    if recon_refine_enabled and args.rank == 0:
        print("Reconstruction/refinement epoch summary:")
        print("  mean_total_loss={:.6f}".format(run_loss.avg))
        print("  mean_coarse_seg_loss={:.6f}".format(run_coarse_seg_loss.avg))
        if freeze_pretrained_specialist:
            print("  coarse_seg_loss_status=diagnostic_only")
        if refinement_enabled:
            print("  mean_refine_loss={:.6f}".format(run_refine_loss.avg))
            print("  mean_weighted_refine_loss={:.6f}".format(run_weighted_refine_loss.avg))
        else:
            print("  mean_refine_loss=disabled")
            print("  mean_weighted_refine_loss=disabled")
        if reconstruction_enabled:
            print("  mean_reconstruction_loss={:.6f}".format(run_reconstruction_loss.avg))
            print(
                "  mean_weighted_reconstruction_loss={:.6f}".format(
                    run_weighted_reconstruction_loss.avg
                )
            )
        else:
            print("  mean_reconstruction_loss=disabled")
            print("  mean_weighted_reconstruction_loss=disabled")
        if gradient_norms is not None:
            print("Gradient diagnostics:")
            for group, value in gradient_norms.items():
                print("  {}_grad_norm={}".format(group, "disabled" if value is None else f"{value:.6e}"))
        if parameter_updates is not None:
            print("Parameter update diagnostics (sampled):")
            for group, value in parameter_updates.items():
                print("  {}_relative_update={:.6e}".format(group, value))
    if teacher is not None:
        if any(parameter.requires_grad or parameter.grad is not None for parameter in teacher.parameters()):
            raise RuntimeError("Frozen KD teacher acquired gradients")
        if teacher_parameter_versions != [parameter._version for parameter in teacher.parameters()]:
            raise RuntimeError("Frozen KD teacher parameters changed during training")
        if teacher_calls != kd_batches:
            raise RuntimeError("Teacher call accounting is inconsistent")
    if cross_segmentation_only and kd_batches > 0 and compensator_gradient_batches == 0:
        raise RuntimeError("Segmentation loss produced no compensator gradients during the epoch")
    if b6_enabled and b6_batches > 0 and correction_gradient_batches == 0:
        raise RuntimeError("B6a objective produced no correction-head gradients during the epoch")
    args._last_train_metrics = {
        "segmentation_loss": float(run_seg_loss.avg),
        "coarse_seg_loss": float(run_coarse_seg_loss.avg),
        "refine_loss": float(run_refine_loss.avg) if refinement_enabled else None,
        "reconstruction_loss": (
            float(run_reconstruction_loss.avg) if reconstruction_enabled else None
        ),
        "weighted_refine_loss": (
            float(run_weighted_refine_loss.avg) if refinement_enabled else None
        ),
        "weighted_reconstruction_loss": (
            float(run_weighted_reconstruction_loss.avg) if reconstruction_enabled else None
        ),
        "gradient_norms": gradient_norms,
        "parameter_updates": parameter_updates,
        "kd_loss": float(run_kd_loss.avg),
        "weighted_kd_loss": float(run_weighted_kd_loss.avg),
        "feature_kd_loss": float(run_feature_kd_loss.avg),
        "weighted_feature_kd_loss": float(run_weighted_feature_kd_loss.avg),
        "delta_loss": float(run_delta_loss.avg),
        "weighted_delta_loss": float(run_weighted_delta_loss.avg),
        "kd_et_loss": float(run_kd_regions["et"].avg),
        "kd_tc_loss": float(run_kd_regions["tc"].avg),
        "kd_wt_loss": float(run_kd_regions["wt"].avg),
        "total_loss": float(run_loss.avg),
        "kd_batches": int(kd_batches),
        "teacher_calls": int(teacher_calls),
        "feature_compensation_active": bool(compensation_enabled and kd_batches > 0),
        "multi_scale_compensation_active": bool(multi_enabled and kd_batches > 0),
        "cross_scale_compensation_active": bool(cross_enabled and kd_batches > 0),
        "training_condition": "no_t1c" if cross_segmentation_only else None,
        "trainable_parameter_count": trainable_parameter_count,
        "compensator_gradient_batches": int(compensator_gradient_batches),
        "correction_gradient_batches": int(correction_gradient_batches),
        "b6_active_batches": int(b6_batches),
        "b6_dice_loss": float(run_b6_dice.avg),
        "b6_bce_loss": float(run_b6_bce.avg),
        "b6_delta_regularization": float(run_b6_delta_reg.avg),
        "presence_loss": float(run_presence_loss.avg),
        "presence_et_accuracy": float(run_presence_et_accuracy.avg),
        "presence_tc_accuracy": float(run_presence_tc_accuracy.avg),
        "L24": float(run_scale_delta_losses["24"].avg),
        "L48": float(run_scale_delta_losses["48"].avg),
        "L96": float(run_scale_delta_losses["96"].avg),
        "weighted_L24": float(run_scale_weighted_losses["24"].avg),
        "weighted_L48": float(run_scale_weighted_losses["48"].avg),
        "weighted_L96": float(run_scale_weighted_losses["96"].avg),
        "Lzero24": float(run_zero_losses["24"].avg),
        "Lzero48": float(run_zero_losses["48"].avg),
        "Lzero96": float(run_zero_losses["96"].avg),
        "relative_reduction24": float(run_relative_reductions["24"].avg),
        "relative_reduction48": float(run_relative_reductions["48"].avg),
        "relative_reduction96": float(run_relative_reductions["96"].avg),
        "student_feature_shape": student_feature_shape,
        "teacher_feature_shape": teacher_feature_shape,
        "mask_counts": dict(mask_counts),
        "crop_diagnostics": crop_diagnostics,
        "ettc_crop_diagnostics": ettc_crop_diagnostics,
    }
    if cross_segmentation_only:
        for name in (
            "delta_loss",
            "weighted_delta_loss",
            "L24",
            "L48",
            "L96",
            "weighted_L24",
            "weighted_L48",
            "weighted_L96",
            "Lzero24",
            "Lzero48",
            "Lzero96",
            "relative_reduction24",
            "relative_reduction48",
            "relative_reduction96",
        ):
            args._last_train_metrics.pop(name)
    return run_loss.avg


def val_epoch(
    model,
    loader,
    epoch,
    acc_func,
    args,
    model_inferer=None,
    post_sigmoid=None,
    post_pred=None,
    modality_mask=None,
    condition_name="all",
):
    model.eval()
    start_time = time.time()
    run_acc = AverageMeter()
    run_coarse_acc = AverageMeter()
    run_reconstruction_mae = AverageMeter()
    recon_refine_config = getattr(args, "t1c_recon_refine", {})
    recon_refine_enabled = recon_refine_config.get("enabled", False)
    reconstruction_enabled = recon_refine_enabled and recon_refine_config.get(
        "enable_t1c_reconstruction", False
    )

    with torch.no_grad():
        for idx, batch_data in enumerate(loader):
            data, target = batch_data["image"], batch_data["label"]
            data, target = data.cuda(args.rank), target.cuda(args.rank)
            _assert_specialist_tensor(data, args)
            if modality_mask is not None:
                data = apply_fixed_modality_mask(data, modality_mask)
            with autocast(enabled=args.amp):
                if supports_modality_mask(model) and modality_mask is not None:
                    mask = data.new_tensor(modality_mask).view(1, -1)
                    logits = model_inferer(data, modality_mask=mask)
                else:
                    logits = model_inferer(data)
                if recon_refine_enabled:
                    coarse_logits = model_inferer(data, coarse_only=True)
                if reconstruction_enabled:
                    if "t1c_target" not in batch_data:
                        raise RuntimeError("T1c reconstruction validation requires t1c_target")
                    t1c_reconstruction = model_inferer(data, reconstruction_only=True)
                    t1c_target = batch_data["t1c_target"].cuda(args.rank)
                    reconstruction_mae = F.l1_loss(t1c_reconstruction, t1c_target)
                    if args.distributed:
                        mae_values = distributed_all_gather(
                            [reconstruction_mae],
                            out_numpy=True,
                            is_valid=idx < loader.sampler.valid_length,
                        )[0]
                        run_reconstruction_mae.update(float(np.mean(mae_values)))
                    else:
                        run_reconstruction_mae.update(reconstruction_mae.item())
            _assert_specialist_output(logits, args)
            val_labels_list = decollate_batch(target)
            val_outputs_list = decollate_batch(logits)
            val_output_convert = [post_pred(post_sigmoid(val_pred_tensor)) for val_pred_tensor in val_outputs_list]
            acc_func.reset()
            acc_func(y_pred=val_output_convert, y=val_labels_list)
            acc, not_nans = acc_func.aggregate()
            acc = acc.cuda(args.rank)
            if args.distributed:
                acc_list, not_nans_list = distributed_all_gather(
                    [acc, not_nans], out_numpy=True, is_valid=idx < loader.sampler.valid_length
                )
                for al, nl in zip(acc_list, not_nans_list):
                    run_acc.update(al, n=nl)
            else:
                run_acc.update(acc.cpu().numpy(), n=not_nans.cpu().numpy())
            if recon_refine_enabled:
                coarse_outputs_list = decollate_batch(coarse_logits)
                coarse_output_convert = [
                    post_pred(post_sigmoid(prediction)) for prediction in coarse_outputs_list
                ]
                acc_func.reset()
                acc_func(y_pred=coarse_output_convert, y=val_labels_list)
                coarse_acc, coarse_not_nans = acc_func.aggregate()
                coarse_acc = coarse_acc.cuda(args.rank)
                if args.distributed:
                    coarse_acc_list, coarse_not_nans_list = distributed_all_gather(
                        [coarse_acc, coarse_not_nans],
                        out_numpy=True,
                        is_valid=idx < loader.sampler.valid_length,
                    )
                    for gathered_acc, gathered_not_nans in zip(
                        coarse_acc_list, coarse_not_nans_list
                    ):
                        run_coarse_acc.update(gathered_acc, n=gathered_not_nans)
                else:
                    run_coarse_acc.update(
                        coarse_acc.cpu().numpy(), n=coarse_not_nans.cpu().numpy()
                    )

            if args.rank == 0:
                Dice_TC = run_acc.avg[0]
                Dice_WT = run_acc.avg[1]
                Dice_ET = run_acc.avg[2]
                print(
                    "Val [{}] {}/{} {}/{}".format(condition_name, epoch, args.max_epochs, idx, len(loader)),
                    ", Dice_TC:",
                    Dice_TC,
                    ", Dice_WT:",
                    Dice_WT,
                    ", Dice_ET:",
                    Dice_ET,
                    ", time {:.2f}s".format(time.time() - start_time),
                )
            start_time = time.time()

    if recon_refine_enabled:
        if not hasattr(args, "_validation_coarse_results"):
            args._validation_coarse_results = {}
        args._validation_coarse_results[condition_name] = run_coarse_acc.avg
    if reconstruction_enabled:
        if not hasattr(args, "_validation_reconstruction_mae"):
            args._validation_reconstruction_mae = {}
        args._validation_reconstruction_mae[condition_name] = float(run_reconstruction_mae.avg)
    return run_acc.avg


def _post_training_validation_conditions(args):
    if getattr(args, "evaluate_modality_masks_after_training", False):
        return list(args.validation_modality_masks.items())
    legacy_mask = _legacy_validation_mask(args)
    return [("all" if legacy_mask is None else f"drop_channel_{args.drop_channel}", legacy_mask)]


def _training_validation_condition(args):
    name = getattr(args, "training_validation_mask", "all")
    masks = getattr(args, "validation_modality_masks", {})
    if name in masks:
        return name, masks[name]
    legacy_mask = _legacy_validation_mask(args)
    return ("all" if legacy_mask is None else f"drop_channel_{args.drop_channel}", legacy_mask)


def _training_validation_conditions(args):
    """Return every condition monitored during a configured validation cycle."""
    names = getattr(args, "training_validation_masks", None)
    if not names:
        return [_training_validation_condition(args)]
    masks = getattr(args, "validation_modality_masks", {})
    return [(name, masks[name]) for name in names]


def _primary_checkpoint_filename(args):
    if _specialist_enabled(args):
        return {
            "et_tc_mean": "best_et_tc.pt",
            "wt_dice": "best_wt.pt",
            "mean_dice": "best_mean_dice.pt",
            "reconstruction_mae": "best_reconstruction.pt",
        }[getattr(args, "selection_metric", "et_tc_mean")]
    if getattr(args, "b6", {}).get("enabled", False):
        return "best_b6.pt"
    if getattr(args, "cross_scale_compensation", {}).get("enabled", False):
        return "best_no_t1c.pt"
    if getattr(args, "save_best_all", False):
        return "best_all.pt"
    return "model.pt"


def _selection_score(values, selection_metric):
    """Compute one checkpoint score from repository-ordered TC/WT/ET Dice."""
    if selection_metric == "et_tc_mean":
        return (float(values[_REGION_CHANNELS["et"]]) + float(values[_REGION_CHANNELS["tc"]])) / 2.0
    if selection_metric == "wt_dice":
        return float(values[_REGION_CHANNELS["wt"]])
    if selection_metric == "mean_dice":
        return float(np.mean(values))
    raise ValueError(f"Unsupported checkpoint selection metric '{selection_metric}'")


def _selection_metric_label(selection_metric):
    return {
        "et_tc_mean": "ET/TC mean",
        "wt_dice": "WT Dice",
        "mean_dice": "mean Dice",
        "reconstruction_mae": "reconstruction MAE",
    }[selection_metric]


def _selected_validation_mean(
    results,
    selection_condition,
    current_best,
    selection_metric="mean_dice",
    auxiliary_value=None,
    selection_mode="max",
):
    """Return the configured selection score and whether it improves the best."""
    if selection_condition not in results:
        raise KeyError(f"Validation did not produce selection condition '{selection_condition}'")
    value = (
        float(auxiliary_value)
        if selection_metric == "reconstruction_mae" and auxiliary_value is not None
        else _selection_score(results[selection_condition], selection_metric)
    )
    if selection_metric == "reconstruction_mae" and auxiliary_value is None:
        raise ValueError("reconstruction_mae selection requires a validation reconstruction MAE")
    return value, value < current_best if selection_mode == "min" else value > current_best


def validate_modality_conditions(
    model, loader, epoch, acc_func, args, model_inferer, post_sigmoid, post_pred, conditions=None
):
    if conditions is None:
        conditions = _post_training_validation_conditions(args)
    results = {}
    args._validation_reconstruction_mae = {}
    args._validation_coarse_results = {}
    for name, mask in conditions:
        results[name] = val_epoch(
            model,
            loader,
            epoch=epoch,
            acc_func=acc_func,
            model_inferer=model_inferer,
            args=args,
            post_sigmoid=post_sigmoid,
            post_pred=post_pred,
            modality_mask=mask,
            condition_name=name,
        )
    return results


def _metrics_record(
    epoch,
    results,
    include_b6_score=False,
    include_selection_score=False,
    selection_metric="et_tc_mean",
    reconstruction_mae=None,
    coarse_results=None,
    recon_refine_config=None,
    learning_rate=None,
):
    record = {"epoch": epoch}
    for name, values in results.items():
        record[name] = {
            "ET": float(values[2]),
            "TC": float(values[0]),
            "WT": float(values[1]),
            "mean": float(np.mean(values)),
        }
    if include_b6_score and "no_t1c" in results:
        values = results["no_t1c"]
        record["b6_selection_score"] = (
            float(values[_REGION_CHANNELS["et"]])
            + float(values[_REGION_CHANNELS["tc"]])
        ) / 2.0
    if include_selection_score and "all" in results:
        record["selection_metric"] = selection_metric
        record["selection_score"] = (
            float(reconstruction_mae)
            if selection_metric == "reconstruction_mae" and reconstruction_mae is not None
            else _selection_score(results["all"], selection_metric)
        )
        if selection_metric == "et_tc_mean":
            record["ET_TC_selection_score"] = record["selection_score"]
    if reconstruction_mae is not None:
        record["reconstruction_MAE"] = float(reconstruction_mae)
    recon_refine_config = recon_refine_config or {}
    if recon_refine_config.get("enabled", False) and "all" in results:
        final_values = results["all"]
        coarse_values = (coarse_results or {}).get("all")

        def region_record(values):
            return {
                "ET": float(values[_REGION_CHANNELS["et"]]),
                "TC": float(values[_REGION_CHANNELS["tc"]]),
                "WT": float(values[_REGION_CHANNELS["wt"]]),
                "mean": float(np.mean(values)),
                "ET_TC_mean": _selection_score(values, "et_tc_mean"),
            }

        record["learning_rate"] = learning_rate
        record["coarse"] = region_record(coarse_values) if coarse_values is not None else None
        record["final"] = region_record(final_values)
        record["refined"] = (
            {
                "ET": record["final"]["ET"],
                "TC": record["final"]["TC"],
                "ET_TC_mean": record["final"]["ET_TC_mean"],
            }
            if recon_refine_config.get("enable_refinement", False)
            else None
        )
        record["reconstruction_MAE"] = (
            float(reconstruction_mae) if reconstruction_mae is not None else None
        )
        record["freeze_pretrained_specialist"] = bool(
            recon_refine_config.get("freeze_pretrained_specialist", False)
        )
        record["selection_metric"] = selection_metric
        record["selection_score"] = (
            record["reconstruction_MAE"]
            if selection_metric == "reconstruction_mae"
            else record["final"]["ET_TC_mean"]
        )
        if record["refined"] is not None and record["coarse"] is not None:
            record["refinement_deltas"] = {
                "ET": record["refined"]["ET"] - record["coarse"]["ET"],
                "TC": record["refined"]["TC"] - record["coarse"]["TC"],
                "ET_TC_mean": (
                    record["refined"]["ET_TC_mean"] - record["coarse"]["ET_TC_mean"]
                ),
            }
    return record


def _log_validation_summary(epoch, results, args):
    for name, values in results.items():
        print(
            "Validation summary [{}] {}/{}: ET={:.6f}, TC={:.6f}, WT={:.6f}, mean={:.6f}".format(
                name,
                epoch,
                max(args.max_epochs - 1, 0),
                values[2],
                values[0],
                values[1],
                np.mean(values),
            )
        )
    recon_config = getattr(args, "t1c_recon_refine", {})
    if recon_config.get("enabled", False) and "all" in results:
        final_values = results["all"]
        coarse_values = getattr(args, "_validation_coarse_results", {}).get("all")
        final_score = _selection_score(final_values, "et_tc_mean")
        print("Validation epoch {}".format(epoch))
        if coarse_values is not None:
            coarse_score = _selection_score(coarse_values, "et_tc_mean")
            print("COARSE")
            print("  ET: {:.6f}".format(coarse_values[_REGION_CHANNELS["et"]]))
            print("  TC: {:.6f}".format(coarse_values[_REGION_CHANNELS["tc"]]))
            print("  WT: {:.6f}".format(coarse_values[_REGION_CHANNELS["wt"]]))
            print("  mean: {:.6f}".format(float(np.mean(coarse_values))))
            print("  ET_TC_mean: {:.6f}".format(coarse_score))
        if recon_config.get("enable_refinement", False):
            print("REFINED")
            print("  ET: {:.6f}".format(final_values[_REGION_CHANNELS["et"]]))
            print("  TC: {:.6f}".format(final_values[_REGION_CHANNELS["tc"]]))
            print("  ET_TC_mean: {:.6f}".format(final_score))
            if coarse_values is not None:
                print("Refinement deltas:")
                print(
                    "  ET: {:+.6f}".format(
                        final_values[_REGION_CHANNELS["et"]]
                        - coarse_values[_REGION_CHANNELS["et"]]
                    )
                )
                print(
                    "  TC: {:+.6f}".format(
                        final_values[_REGION_CHANNELS["tc"]]
                        - coarse_values[_REGION_CHANNELS["tc"]]
                    )
                )
                print("  ET_TC_mean: {:+.6f}".format(final_score - coarse_score))
        print("FINAL")
        print("  ET: {:.6f}".format(final_values[_REGION_CHANNELS["et"]]))
        print("  TC: {:.6f}".format(final_values[_REGION_CHANNELS["tc"]]))
        print("  WT: {:.6f}".format(final_values[_REGION_CHANNELS["wt"]]))
        print("  mean: {:.6f}".format(float(np.mean(final_values))))
        print("  ET_TC_mean: {:.6f}".format(final_score))
        baseline = recon_config.get("baseline_metrics")
        if baseline:
            print("Baseline deltas:")
            print("  delta_ET_vs_baseline: {:+.6f}".format(final_values[2] - baseline["ET"]))
            print("  delta_TC_vs_baseline: {:+.6f}".format(final_values[0] - baseline["TC"]))
            print("  delta_WT_vs_baseline: {:+.6f}".format(final_values[1] - baseline["WT"]))
            print(
                "  delta_vs_baseline_ET_TC: {:+.6f}".format(
                    final_score - baseline["ET_TC_mean"]
                )
            )
            if recon_config.get("freeze_pretrained_specialist", False) and coarse_values is not None:
                print("Frozen coarse baseline consistency:")
                print(
                    "  coarse_delta_ET_vs_baseline: {:+.6f}".format(
                        coarse_values[2] - baseline["ET"]
                    )
                )
                print(
                    "  coarse_delta_TC_vs_baseline: {:+.6f}".format(
                        coarse_values[0] - baseline["TC"]
                    )
                )
                print(
                    "  coarse_delta_WT_vs_baseline: {:+.6f}".format(
                        coarse_values[1] - baseline["WT"]
                    )
                )
                print(
                    "  coarse_delta_ET_TC_vs_baseline: {:+.6f}".format(
                        coarse_score - baseline["ET_TC_mean"]
                    )
                )
                print(
                    "  final_delta_ET_vs_baseline: {:+.6f}".format(
                        final_values[2] - baseline["ET"]
                    )
                )
                print(
                    "  final_delta_TC_vs_baseline: {:+.6f}".format(
                        final_values[0] - baseline["TC"]
                    )
                )
                print(
                    "  final_delta_WT_vs_baseline: {:+.6f}".format(
                        final_values[1] - baseline["WT"]
                    )
                )
                print(
                    "  final_delta_ET_TC_vs_baseline: {:+.6f}".format(
                        final_score - baseline["ET_TC_mean"]
                    )
                )
    if getattr(args, "b6", {}).get("enabled", False) and "no_t1c" in results:
        values = results["no_t1c"]
        score = (float(values[_REGION_CHANNELS["et"]]) + float(values[_REGION_CHANNELS["tc"]])) / 2.0
        print("B6 target score [no_t1c] (ET+TC)/2={:.6f}".format(score))
    if _specialist_enabled(args) and "all" in results:
        values = results["all"]
        selection_metric = getattr(args, "selection_metric", "et_tc_mean")
        score = (
            getattr(args, "_validation_reconstruction_mae", {}).get("all")
            if selection_metric == "reconstruction_mae"
            else _selection_score(values, selection_metric)
        )
        print("3ch specialist:")
        print("  ET: {:.6f}".format(values[_REGION_CHANNELS["et"]]))
        print("  TC: {:.6f}".format(values[_REGION_CHANNELS["tc"]]))
        print("  WT: {:.6f}".format(values[_REGION_CHANNELS["wt"]]))
        print("  mean: {:.6f}".format(float(np.mean(values))))
        print("{} selection score: {:.6f}".format(_selection_metric_label(selection_metric), score))
        reconstruction_mae = getattr(args, "_validation_reconstruction_mae", {}).get("all")
        if reconstruction_mae is not None:
            print("  reconstruction_MAE: {:.6f}".format(reconstruction_mae))


def _log_b5_comparison(results, args):
    """Print fixed historical references only after a B5 evaluation."""
    if not getattr(args, "multi_scale_compensation", {}).get("enabled", False):
        return
    print("B5 mean-Dice comparison (historical fold-2 references):")
    for name, values in results.items():
        observed = float(np.mean(values))
        fields = [f"  {name}: B5={observed:.6f}"]
        for baseline, baseline_values in _B5_COMPARISON_MEANS.items():
            if name in baseline_values:
                reference = baseline_values[name]
                fields.append(f"delta_vs_{baseline}={observed - reference:+.6f}")
        print(" ".join(fields))
    if "no_t1c" in results:
        observed = float(np.mean(results["no_t1c"]))
        print(
            "  no_t1c additional references: "
            f"delta_vs_B4b={observed - 0.5308:+.6f} "
            f"delta_vs_B3-uniform={observed - 0.5491:+.6f}"
        )


def _save_validation_metrics(epoch, results, args, filename=None):
    metrics_dir = os.path.join(args.logdir, "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    filename = filename or "epoch_{:04d}.json".format(epoch)
    path = os.path.join(metrics_dir, filename)
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(
            _metrics_record(
                epoch,
                results,
                include_b6_score=getattr(args, "b6", {}).get("enabled", False),
                include_selection_score=_specialist_enabled(args),
                selection_metric=getattr(args, "selection_metric", "et_tc_mean"),
                reconstruction_mae=getattr(args, "_validation_reconstruction_mae", {}).get("all"),
                coarse_results=getattr(args, "_validation_coarse_results", {}),
                recon_refine_config=getattr(args, "t1c_recon_refine", {}),
                learning_rate=getattr(args, "_current_learning_rate", None),
            ),
            stream,
            indent=2,
        )
    print("Saved validation metrics", path)


def save_checkpoint(
    model,
    epoch,
    args,
    filename="model.pt",
    best_acc=0,
    optimizer=None,
    scheduler=None,
    selection_metrics=None,
):
    state_dict = model.state_dict() if not args.distributed else model.module.state_dict()
    save_dict = {"epoch": epoch, "best_acc": best_acc, "state_dict": state_dict}
    if optimizer is not None:
        save_dict["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        save_dict["scheduler"] = scheduler.state_dict()
    if selection_metrics is not None:
        save_dict["selection_metrics"] = dict(selection_metrics)
    filename = os.path.join(args.logdir, filename)
    torch.save(save_dict, filename)
    print("Saving checkpoint", filename)


def run_training(
    model,
    train_loader,
    val_loader,
    optimizer,
    loss_func,
    acc_func,
    args,
    model_inferer=None,
    scheduler=None,
    scaler=None,
    start_epoch=0,
    initial_best_metric=None,
    initial_best_epoch=None,
    post_sigmoid=None,
    post_pred=None,
    semantic_classes=None,
    teacher=None,
):
    if getattr(args, "eval_only", False):
        if args.rank == 0:
            dc = getattr(args, "drop_channel", -1)
            if getattr(args, "evaluate_modality_masks_after_training", False):
                print("Eval-only: evaluating configured deterministic modality masks")
            elif dc is not None and dc >= 0:
                print(
                    "Eval-only: missing-modality simulation — zeroing input channel {} "
                    "(0=t1n, 1=t1c, 2=t2w, 3=t2f for typical BraTS GLI JSON order)".format(dc)
                )
            else:
                print("Eval-only: full modalities (no channel zeroing)")
        if args.distributed:
            torch.distributed.barrier()
        epoch_time = time.time()
        validation_results = validate_modality_conditions(
            model, val_loader, 0, acc_func, args, model_inferer, post_sigmoid, post_pred
        )
        if args.rank == 0:
            _log_validation_summary(0, validation_results, args)
            _log_b5_comparison(validation_results, args)
            print("Evaluation time {:.2f}s".format(time.time() - epoch_time))
            if args.config is not None:
                _save_validation_metrics(0, validation_results, args)
        selection = getattr(args, "selection_condition", "all")
        if selection not in validation_results:
            selection = next(iter(validation_results))
        score, _ = _selected_validation_mean(
            validation_results,
            selection,
            -float("inf"),
            getattr(args, "selection_metric", "mean_dice"),
            auxiliary_value=getattr(args, "_validation_reconstruction_mae", {}).get(selection),
            selection_mode=getattr(args, "selection_mode", "max"),
        )
        return score

    writer = None
    if args.logdir is not None and args.rank == 0:
        writer = SummaryWriter(log_dir=args.logdir)
        if args.rank == 0:
            print("Writing Tensorboard logs to ", args.logdir)
    if initial_best_metric is None:
        if getattr(args, "selection_mode", "max") == "min":
            val_acc_max = float("inf")
        else:
            val_acc_max = (
                -float("inf")
                if getattr(args, "evaluate_modality_masks_after_training", False) or _specialist_enabled(args)
                else 0.0
            )
    else:
        val_acc_max = float(initial_best_metric)
    best_epoch = -1 if initial_best_epoch is None else int(initial_best_epoch)
    best_b6_metrics = None
    last_val_acc = np.zeros(3)
    if args.rank == 0 and getattr(args, "drop_channel", -1) >= 0:
        print(
            "NOTE: --drop_channel is set: validation uses missing-modality input; "
            "training still uses all channels. Use --drop_channel -1 for standard val Dice."
        )
    for epoch in range(start_epoch, args.max_epochs):
        if args.distributed:
            train_loader.sampler.set_epoch(epoch)
            torch.distributed.barrier()
        print(args.rank, time.ctime(), "Epoch:", epoch)
        epoch_time = time.time()
        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            scaler=scaler,
            epoch=epoch,
            loss_func=loss_func,
            args=args,
            teacher=teacher,
        )
        if args.rank == 0:
            print(
                "Final training  {}/{}".format(epoch, args.max_epochs - 1),
                "loss: {:.4f}".format(train_loss),
                "| Dice_TC: {:.4f}  Dice_WT: {:.4f}  Dice_ET: {:.4f}".format(
                    last_val_acc[0], last_val_acc[1], last_val_acc[2]
                ),
                "time {:.2f}s".format(time.time() - epoch_time),
            )
        if args.rank == 0 and writer is not None:
            writer.add_scalar("train_loss", train_loss, epoch)
            metrics = getattr(args, "_last_train_metrics", {})
            writer.add_scalar("training/segmentation_loss", metrics.get("segmentation_loss", train_loss), epoch)
            writer.add_scalar("training/total_loss", metrics.get("total_loss", train_loss), epoch)
            writer.add_scalar("training/learning_rate", optimizer.param_groups[0]["lr"], epoch)
            if getattr(args, "t1c_recon_refine", {}).get("enabled", False):
                recon_config = getattr(args, "t1c_recon_refine", {})
                writer.add_scalar(
                    "training/coarse_seg_loss", metrics.get("coarse_seg_loss", 0.0), epoch
                )
                if recon_config.get("enable_refinement", False):
                    writer.add_scalar("training/refine_loss", metrics["refine_loss"], epoch)
                    writer.add_scalar(
                        "training/weighted_refine_loss", metrics["weighted_refine_loss"], epoch
                    )
                if recon_config.get("enable_t1c_reconstruction", False):
                    writer.add_scalar(
                        "training/reconstruction_loss", metrics["reconstruction_loss"], epoch
                    )
                    writer.add_scalar(
                        "training/weighted_reconstruction_loss",
                        metrics["weighted_reconstruction_loss"],
                        epoch,
                    )
            if getattr(args, "experiment_name", None) == "b1_t1c_focused_50_50":
                writer.add_scalar(
                    "training/trainable_parameter_count",
                    metrics.get("trainable_parameter_count", 0),
                    epoch,
                )
            if getattr(args, "knowledge_distillation", {}).get("enabled", False):
                writer.add_scalar("training/kd_total_loss", metrics.get("kd_loss", 0.0), epoch)
                writer.add_scalar(
                    "training/weighted_kd_loss", metrics.get("weighted_kd_loss", 0.0), epoch
                )
                for region in ("et", "tc", "wt"):
                    writer.add_scalar(
                        f"training/kd_{region}_loss", metrics.get(f"kd_{region}_loss", 0.0), epoch
                    )
                writer.add_scalar("training/kd_active_batches", metrics.get("kd_batches", 0), epoch)
            if getattr(args, "feature_kd", {}).get("enabled", False):
                writer.add_scalar("training/feature_kd_loss", metrics.get("feature_kd_loss", 0.0), epoch)
                writer.add_scalar(
                    "training/weighted_feature_kd_loss",
                    metrics.get("weighted_feature_kd_loss", 0.0),
                    epoch,
                )
                writer.add_scalar("training/feature_kd_active_batches", metrics.get("kd_batches", 0), epoch)
            if getattr(args, "feature_compensation", {}).get("enabled", False):
                writer.add_scalar("training/delta_loss", metrics.get("delta_loss", 0.0), epoch)
                writer.add_scalar(
                    "training/weighted_delta_loss", metrics.get("weighted_delta_loss", 0.0), epoch
                )
                writer.add_scalar(
                    "training/feature_compensation_active_batches", metrics.get("kd_batches", 0), epoch
                )
            if getattr(args, "multi_scale_compensation", {}).get("enabled", False):
                for scale in ("24", "48", "96"):
                    writer.add_scalar(f"training/b5_L{scale}", metrics.get(f"L{scale}", 0.0), epoch)
                writer.add_scalar("training/b5_L_delta", metrics.get("delta_loss", 0.0), epoch)
                writer.add_scalar(
                    "training/b5_weighted_delta_loss", metrics.get("weighted_delta_loss", 0.0), epoch
                )
                writer.add_scalar("training/b5_active_batches", metrics.get("kd_batches", 0), epoch)
            if getattr(args, "cross_scale_compensation", {}).get("enabled", False):
                cross_mode = getattr(args, "cross_scale_compensation", {}).get(
                    "mode", "residual_distillation"
                )
                if cross_mode != "segmentation_only":
                    for scale in ("24", "48", "96"):
                        writer.add_scalar(f"training/cross_scale_L{scale}", metrics.get(f"L{scale}", 0.0), epoch)
                        writer.add_scalar(
                            f"training/cross_scale_weighted_L{scale}",
                            metrics.get(f"weighted_L{scale}", 0.0),
                            epoch,
                        )
                        writer.add_scalar(
                            f"training/cross_scale_Lzero{scale}", metrics.get(f"Lzero{scale}", 0.0), epoch
                        )
                        writer.add_scalar(
                            f"training/cross_scale_relative_reduction{scale}",
                            metrics.get(f"relative_reduction{scale}", 0.0),
                            epoch,
                        )
                    writer.add_scalar("training/cross_scale_L_delta", metrics.get("delta_loss", 0.0), epoch)
                    writer.add_scalar(
                        "training/cross_scale_weighted_delta_loss",
                        metrics.get("weighted_delta_loss", 0.0),
                        epoch,
                    )
                else:
                    writer.add_scalar(
                        "training/cross_scale_compensation_active",
                        float(metrics.get("cross_scale_compensation_active", False)),
                        epoch,
                    )
                    writer.add_scalar(
                        "training/trainable_parameter_count",
                        metrics.get("trainable_parameter_count", 0),
                        epoch,
                    )
            if getattr(args, "b6", {}).get("enabled", False):
                writer.add_scalar("training/b6_dice_tc_et", metrics.get("b6_dice_loss", 0.0), epoch)
                writer.add_scalar("training/b6_bce_tc_et", metrics.get("b6_bce_loss", 0.0), epoch)
                writer.add_scalar(
                    "training/b6_delta_regularization",
                    metrics.get("b6_delta_regularization", 0.0),
                    epoch,
                )
            if getattr(args, "lesion_presence", {}).get("enabled", False):
                writer.add_scalar("training/presence_loss", metrics.get("presence_loss", 0.0), epoch)
                writer.add_scalar(
                    "training/ET_presence_accuracy",
                    metrics.get("presence_et_accuracy", 0.0),
                    epoch,
                )
                writer.add_scalar(
                    "training/TC_presence_accuracy",
                    metrics.get("presence_tc_accuracy", 0.0),
                    epoch,
                )
            for name, count in metrics.get("ettc_crop_diagnostics", {}).items():
                writer.add_scalar(f"training/crop_center_count/{name}", count, epoch)
            for name, count in metrics.get("mask_counts", {}).items():
                writer.add_scalar(f"training/modality_count/{name}", count, epoch)
        b_new_best = False
        if (epoch + 1) % args.val_every == 0:
            if args.distributed:
                torch.distributed.barrier()
            epoch_time = time.time()
            args._current_learning_rate = optimizer.param_groups[0]["lr"]
            validation_results = validate_modality_conditions(
                model,
                val_loader,
                epoch,
                acc_func,
                args,
                model_inferer,
                post_sigmoid,
                post_pred,
                conditions=_training_validation_conditions(args),
            )

            if args.rank == 0:
                selection = getattr(args, "selection_condition", "all")
                if selection not in validation_results:
                    selection = next(iter(validation_results))
                val_acc = validation_results[selection]
                Dice_TC = val_acc[0]
                Dice_WT = val_acc[1]
                Dice_ET = val_acc[2]
                last_val_acc = val_acc
                print(
                    "Final validation stats [{}] {}/{}".format(selection, epoch, args.max_epochs - 1),
                    ", Dice_TC:",
                    Dice_TC,
                    ", Dice_WT:",
                    Dice_WT,
                    ", Dice_ET:",
                    Dice_ET,
                    ", time {:.2f}s".format(time.time() - epoch_time),
                )

                if writer is not None:
                    writer.add_scalar("Mean_Val_Dice", np.mean(val_acc), epoch)
                    if semantic_classes is not None:
                        for index, metric_name in enumerate(semantic_classes):
                            if index < val_acc.size:
                                writer.add_scalar(metric_name, val_acc[index], epoch)
                    for condition, condition_acc in validation_results.items():
                        writer.add_scalar(f"validation/{condition}/mean_dice", np.mean(condition_acc), epoch)
                        if semantic_classes is not None:
                            for index, metric_name in enumerate(semantic_classes):
                                if index < condition_acc.size:
                                    writer.add_scalar(
                                        f"validation/{condition}/{metric_name}", condition_acc[index], epoch
                                    )
                    if getattr(args, "b6", {}).get("enabled", False):
                        no_t1c = validation_results["no_t1c"]
                        writer.add_scalar(
                            "validation/b6_selection_score",
                            (float(no_t1c[_REGION_CHANNELS["et"]]) + float(no_t1c[_REGION_CHANNELS["tc"]])) / 2.0,
                            epoch,
                        )
                    if _specialist_enabled(args):
                        selection_metric = getattr(args, "selection_metric", "et_tc_mean")
                        selection_score = (
                            getattr(args, "_validation_reconstruction_mae", {}).get(selection)
                            if selection_metric == "reconstruction_mae"
                            else _selection_score(val_acc, selection_metric)
                        )
                        writer.add_scalar(
                            "validation/selection_score",
                            selection_score,
                            epoch,
                        )
                        if selection_metric == "et_tc_mean":
                            writer.add_scalar(
                                "validation/ET_TC_selection_score", selection_score, epoch
                            )
                    reconstruction_mae = getattr(
                        args, "_validation_reconstruction_mae", {}
                    ).get(selection)
                    if reconstruction_mae is not None:
                        writer.add_scalar(
                            "validation/reconstruction_MAE", reconstruction_mae, epoch
                        )
                    recon_config = getattr(args, "t1c_recon_refine", {})
                    coarse_values = getattr(args, "_validation_coarse_results", {}).get(
                        selection
                    )
                    if recon_config.get("enabled", False) and coarse_values is not None:
                        coarse_score = _selection_score(coarse_values, "et_tc_mean")
                        writer.add_scalar("validation/coarse_ET", coarse_values[2], epoch)
                        writer.add_scalar("validation/coarse_TC", coarse_values[0], epoch)
                        writer.add_scalar("validation/coarse_WT", coarse_values[1], epoch)
                        writer.add_scalar(
                            "validation/coarse_mean", float(np.mean(coarse_values)), epoch
                        )
                        writer.add_scalar(
                            "validation/coarse_ET_TC_mean", coarse_score, epoch
                        )
                        if recon_config.get("enable_refinement", False):
                            final_score = _selection_score(val_acc, "et_tc_mean")
                            writer.add_scalar("validation/refined_ET", val_acc[2], epoch)
                            writer.add_scalar("validation/refined_TC", val_acc[0], epoch)
                            writer.add_scalar(
                                "validation/refined_ET_TC_mean", final_score, epoch
                            )
                            writer.add_scalar(
                                "validation/delta_ET_refine", val_acc[2] - coarse_values[2], epoch
                            )
                            writer.add_scalar(
                                "validation/delta_TC_refine", val_acc[0] - coarse_values[0], epoch
                            )
                            writer.add_scalar(
                                "validation/delta_ET_TC_refine",
                                final_score - coarse_score,
                                epoch,
                            )
                if args.config is not None:
                    _save_validation_metrics(epoch, validation_results, args)
                _log_validation_summary(epoch, validation_results, args)
                val_avg_acc, is_new_best = _selected_validation_mean(
                    validation_results,
                    selection,
                    val_acc_max,
                    getattr(args, "selection_metric", "mean_dice"),
                    auxiliary_value=getattr(
                        args, "_validation_reconstruction_mae", {}
                    ).get(selection),
                    selection_mode=getattr(args, "selection_mode", "max"),
                )
                if is_new_best:
                    cross_enabled = getattr(args, "cross_scale_compensation", {}).get("enabled", False)
                    b6_enabled = getattr(args, "b6", {}).get("enabled", False)
                    label = (
                        "3ch specialist {}".format(
                            _selection_metric_label(getattr(args, "selection_metric", "et_tc_mean"))
                        )
                        if _specialist_enabled(args)
                        else ("B6 no-T1c ET/TC" if b6_enabled else ("no-T1c" if cross_enabled else ""))
                    )
                    print("new best {} ({:.6f} --> {:.6f}). ".format(label, val_acc_max, val_avg_acc))
                    val_acc_max = val_avg_acc
                    best_epoch = epoch
                    if b6_enabled:
                        no_t1c = validation_results["no_t1c"]
                        best_b6_metrics = {
                            "no_t1c_ET": float(no_t1c[_REGION_CHANNELS["et"]]),
                            "no_t1c_TC": float(no_t1c[_REGION_CHANNELS["tc"]]),
                            "score": float(val_avg_acc),
                            "all_mean": float(np.mean(validation_results["all"])),
                        }
                    recon_config = getattr(args, "t1c_recon_refine", {})
                    if recon_config.get("enabled", False):
                        final_values = validation_results[selection]
                        coarse_values = getattr(args, "_validation_coarse_results", {}).get(
                            selection
                        )
                        best_b6_metrics = {
                            "selection_metric": getattr(args, "selection_metric", "et_tc_mean"),
                            "selection_score": float(val_avg_acc),
                            "freeze_pretrained_specialist": bool(
                                recon_config.get("freeze_pretrained_specialist", False)
                            ),
                            "coarse_ET": float(coarse_values[_REGION_CHANNELS["et"]]),
                            "coarse_TC": float(coarse_values[_REGION_CHANNELS["tc"]]),
                            "coarse_ET_TC_mean": _selection_score(
                                coarse_values, "et_tc_mean"
                            ),
                            "final_ET": float(final_values[_REGION_CHANNELS["et"]]),
                            "final_TC": float(final_values[_REGION_CHANNELS["tc"]]),
                            "final_ET_TC_mean": _selection_score(
                                final_values, "et_tc_mean"
                            ),
                            "reconstruction_MAE": getattr(
                                args, "_validation_reconstruction_mae", {}
                            ).get(selection),
                        }
                        if recon_config.get("enable_refinement", False):
                            best_b6_metrics.update(
                                refined_ET=best_b6_metrics["final_ET"],
                                refined_TC=best_b6_metrics["final_TC"],
                                delta_ET_refine=(
                                    best_b6_metrics["final_ET"]
                                    - best_b6_metrics["coarse_ET"]
                                ),
                                delta_TC_refine=(
                                    best_b6_metrics["final_TC"]
                                    - best_b6_metrics["coarse_TC"]
                                ),
                            )
                    b_new_best = True
                    if args.rank == 0 and args.logdir is not None and args.save_checkpoint:
                        save_checkpoint(
                            model,
                            epoch,
                            args,
                            filename=_primary_checkpoint_filename(args),
                            best_acc=val_acc_max,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            selection_metrics=best_b6_metrics,
                        )
                if _specialist_enabled(args):
                    metric_label = _selection_metric_label(
                        getattr(args, "selection_metric", "et_tc_mean")
                    )
                    print("Best {} score so far: {:.6f} (epoch {})".format(metric_label, val_acc_max, best_epoch))
                elif getattr(args, "b6", {}).get("enabled", False):
                    print("Current best B6 no-T1c ET/TC score: {:.6f} (epoch {})".format(val_acc_max, best_epoch))
                else:
                    print(
                        "Current best all-modal mean Dice: {:.6f} (epoch {})".format(
                            val_acc_max, best_epoch
                        )
                        if selection == "all"
                        else "Current best [{}] mean Dice: {:.6f} (epoch {})".format(
                            selection, val_acc_max, best_epoch
                        )
                    )
            cross_enabled = getattr(args, "cross_scale_compensation", {}).get("enabled", False)
            b6_enabled = getattr(args, "b6", {}).get("enabled", False)
            specialist_enabled = _specialist_enabled(args)
            if (
                args.rank == 0
                and args.logdir is not None
                and args.save_checkpoint
                and not cross_enabled
                and not b6_enabled
                and not specialist_enabled
                and not getattr(args, "save_best_all", False)
            ):
                save_checkpoint(model, epoch, args, best_acc=val_acc_max, filename="model_final.pt")
                if b_new_best:
                    print("Copying to model.pt new best model!!!!")
                    shutil.copyfile(os.path.join(args.logdir, "model_final.pt"), os.path.join(args.logdir, "model.pt"))

        if scheduler is not None:
            scheduler.step()
        if args.rank == 0 and args.logdir is not None and args.save_checkpoint:
            if (
                getattr(args, "cross_scale_compensation", {}).get("enabled", False)
                or getattr(args, "b6", {}).get("enabled", False)
                or getattr(args, "save_best_all", False)
                or _specialist_enabled(args)
            ) and getattr(args, "save_last", True):
                save_checkpoint(model, epoch, args, best_acc=val_acc_max, filename="last.pt")
            save_training_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                best_metric=val_acc_max,
                best_epoch=best_epoch,
                args=args,
            )

    if getattr(args, "evaluate_modality_masks_after_training", False):
        if args.distributed:
            torch.distributed.barrier()
        cross_enabled = getattr(args, "cross_scale_compensation", {}).get("enabled", False)
        b6_enabled = getattr(args, "b6", {}).get("enabled", False)
        best_filename = _primary_checkpoint_filename(args)
        best_checkpoint_path = os.path.join(args.logdir, best_filename)
        if not os.path.isfile(best_checkpoint_path):
            raise FileNotFoundError(
                "Post-training modality evaluation requires the best checkpoint at "
                f"'{best_checkpoint_path}'"
            )
        checkpoint = load_checkpoint_file(best_checkpoint_path)
        checkpoint_model = model.module if args.distributed else model
        checkpoint_model.load_state_dict(checkpoint["state_dict"])
        best_epoch = int(checkpoint.get("epoch", args.max_epochs - 1))
        if args.rank == 0:
            print(
                "Loaded best {} checkpoint for post-training evaluation: ".format(
                    "B6 ET/TC" if b6_enabled else ("no-T1c" if cross_enabled else "full-modality")
                )
                + f"epoch={best_epoch}, selection_score={float(checkpoint.get('best_acc', val_acc_max)):.6f}"
            )
            if b6_enabled and checkpoint.get("selection_metrics"):
                metrics = checkpoint["selection_metrics"]
                print("Best B6 score:")
                print("  epoch:", best_epoch)
                print("  no_t1c_ET: {:.6f}".format(metrics["no_t1c_ET"]))
                print("  no_t1c_TC: {:.6f}".format(metrics["no_t1c_TC"]))
                print("  score: {:.6f}".format(metrics["score"]))
                print("  all_mean: {:.6f}".format(metrics["all_mean"]))
        post_training_results = validate_modality_conditions(
            model,
            val_loader,
            best_epoch,
            acc_func,
            args,
            model_inferer,
            post_sigmoid,
            post_pred,
        )
        if args.rank == 0:
            print("Post-training deterministic modality evaluation (best checkpoint):")
            _log_validation_summary(best_epoch, post_training_results, args)
            _log_b5_comparison(post_training_results, args)
            _save_validation_metrics(
                best_epoch, post_training_results, args, filename="post_training_best_checkpoint.json"
            )

    if _specialist_enabled(args):
        if args.distributed:
            torch.distributed.barrier()
        best_checkpoint_path = os.path.join(args.logdir, _primary_checkpoint_filename(args))
        if not os.path.isfile(best_checkpoint_path):
            raise FileNotFoundError(
                f"3-channel specialist best checkpoint was not found at '{best_checkpoint_path}'"
            )
        checkpoint = load_checkpoint_file(best_checkpoint_path)
        checkpoint_model = model.module if args.distributed else model
        checkpoint_model.load_state_dict(checkpoint["state_dict"])
        best_epoch = int(checkpoint["epoch"])
        final_results = validate_modality_conditions(
            model,
            val_loader,
            best_epoch,
            acc_func,
            args,
            model_inferer,
            post_sigmoid,
            post_pred,
            conditions=[("all", None)],
        )
        if args.rank == 0:
            values = final_results["all"]
            specialist_metrics = {
                "ET": float(values[_REGION_CHANNELS["et"]]),
                "TC": float(values[_REGION_CHANNELS["tc"]]),
                "WT": float(values[_REGION_CHANNELS["wt"]]),
                "mean": float(np.mean(values)),
            }
            specialist_metrics["ET/TC score"] = (
                specialist_metrics["ET"] + specialist_metrics["TC"]
            ) / 2.0
            selection_metric = getattr(args, "selection_metric", "et_tc_mean")
            print(
                "Loaded best {} checkpoint: epoch={}, selection_score={:.6f}".format(
                    _selection_metric_label(selection_metric), best_epoch, float(checkpoint["best_acc"])
                )
            )
            excluded_modality = getattr(args, "specialist", {}).get("excluded_modality")
            if excluded_modality == "t1c":
                b1_metrics = dict(_B1_NO_T1C_REFERENCE)
                b1_metrics["ET/TC score"] = (b1_metrics["ET"] + b1_metrics["TC"]) / 2.0
                print("Metric              B1-weighted    3ch specialist    delta")
                for name in ("ET", "TC", "WT", "mean", "ET/TC score"):
                    reference = b1_metrics[name]
                    observed = specialist_metrics[name]
                    print(f"{name:<18} {reference:>11.6f}    {observed:>14.6f}    {observed-reference:+.6f}")
                print("B3-uniform fold-2 no-T1c mean (reference only): 0.549057")
            else:
                print(f"3-channel specialist excluding {excluded_modality}:")
                for name in ("ET", "TC", "WT", "mean", "ET/TC score"):
                    print(f"  {name}: {specialist_metrics[name]:.6f}")
            _save_validation_metrics(
                best_epoch,
                final_results,
                args,
                filename="post_training_{}_checkpoint.json".format(
                    _primary_checkpoint_filename(args).removesuffix(".pt")
                ),
            )

    print("Training Finished !, Best Accuracy: ", val_acc_max)

    return val_acc_max
