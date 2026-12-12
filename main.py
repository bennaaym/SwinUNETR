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

import argparse
import atexit
import copy
import os
import random
import sys
from functools import partial

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.parallel
import torch.utils.data.distributed
from optimizers.lr_scheduler import LinearWarmupCosineAnnealingLR
from torch.cuda.amp import GradScaler
from trainer import run_training
from models import (
    DEEPEST_ENCODER_FEATURE_LEVEL,
    DEEPEST_ENCODER_FEATURE_TENSOR,
    SWINUNETR,
    SWINUNETR_B2,
    SWINUNETR_B3,
    build_model,
)
from utils.checkpoint import (
    load_checkpoint_file,
    load_model_weights,
    load_reconstruction_branch_weights,
    load_training_checkpoint,
)
from utils.data_utils import get_loader
from utils.config import (
    C4_REVISED_CROP_EXPERIMENTS,
    config_to_argparse_defaults,
    load_experiment_config,
    log_experiment_config,
    save_resolved_config,
)

from monai.inferers import sliding_window_inference
from monai.losses import DiceLoss
from monai.metrics import DiceMetric
from monai.transforms import Activations, AsDiscrete, Compose
from monai.utils.enums import MetricReduction


class _TeeStream:
    """Mirror a text stream to both the console and the run log."""

    def __init__(self, console, log_file):
        self.console = console
        self.log_file = log_file

    def write(self, text):
        self.console.write(text)
        self.log_file.write(text)
        return len(text)

    def flush(self):
        self.console.flush()
        self.log_file.flush()

    def __getattr__(self, name):
        return getattr(self.console, name)


def _enable_run_logging(args):
    """Tee rank-zero stdout/stderr to ``<logdir>/training.log``."""
    if args.rank != 0:
        return None
    os.makedirs(args.logdir, exist_ok=True)
    path = os.path.join(args.logdir, "training.log")
    append = args.resume is not None or args.eval_only
    log_file = open(path, "a" if append else "w", encoding="utf-8", buffering=1)
    original_stdout, original_stderr = sys.stdout, sys.stderr
    sys.stdout = _TeeStream(original_stdout, log_file)
    sys.stderr = _TeeStream(original_stderr, log_file)

    def close_log():
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except (AttributeError, ValueError):
                pass
        if not log_file.closed:
            log_file.close()

    atexit.register(close_log)
    print("Console logging:", path, "(append)" if append else "(new file)")
    return path

parser = argparse.ArgumentParser(description="Swin UNETR segmentation pipeline for BRATS Challenge")
parser.add_argument("--config", default=None, type=str, help="YAML experiment configuration")
parser.add_argument("--seed", default=None, type=int, help="random seed (normally supplied by YAML)")
parser.add_argument(
    "--checkpoint",
    default=None,
    help="load a legacy/model-only checkpoint (does not restore optimizer or scheduler state)",
)
parser.add_argument(
    "--resume",
    default=None,
    type=str,
    help="resume all training state from a checkpoint_latest.pt file",
)
parser.add_argument("--logdir", default="test", type=str, help="directory to save the tensorboard logs")
parser.add_argument("--fold", default=0, type=int, help="data fold")
parser.add_argument("--pretrained_model_name", default="model.pt", type=str, help="pretrained model name")
parser.add_argument("--data_dir", default="/dataset/brats2021/", type=str, help="dataset directory")
parser.add_argument("--json_list", default="./jsons/brats21_folds.json", type=str, help="dataset json file")
parser.add_argument("--save_checkpoint", action="store_true", help="save checkpoint during training")
parser.add_argument("--max_epochs", default=300, type=int, help="max number of training epochs")
parser.add_argument("--batch_size", default=1, type=int, help="number of batch size")
parser.add_argument("--sw_batch_size", default=4, type=int, help="number of sliding window batch size")
parser.add_argument("--optim_lr", default=1e-4, type=float, help="optimization learning rate")
parser.add_argument("--optim_name", default="adamw", type=str, help="optimization algorithm")
parser.add_argument("--reg_weight", default=1e-5, type=float, help="regularization weight")
parser.add_argument("--momentum", default=0.99, type=float, help="momentum")
parser.add_argument("--noamp", action="store_true", help="do NOT use amp for training")
parser.add_argument("--val_every", default=100, type=int, help="validation frequency")
parser.add_argument("--distributed", action="store_true", help="start distributed training")
parser.add_argument("--world_size", default=1, type=int, help="number of nodes for distributed training")
parser.add_argument("--rank", default=0, type=int, help="node rank for distributed training")
parser.add_argument("--dist-url", default="tcp://127.0.0.1:23456", type=str, help="distributed url")
parser.add_argument("--dist-backend", default="nccl", type=str, help="distributed backend")
parser.add_argument("--norm_name", default="instance", type=str, help="normalization name")
parser.add_argument("--workers", default=8, type=int, help="number of workers")
parser.add_argument("--feature_size", default=48, type=int, help="feature size")
parser.add_argument(
    "--architecture",
    default=SWINUNETR,
    choices=[SWINUNETR, SWINUNETR_B2, SWINUNETR_B3],
    help="model architecture",
)
parser.add_argument("--in_channels", default=4, type=int, help="number of input channels")
parser.add_argument("--out_channels", default=3, type=int, help="number of output channels")
parser.add_argument("--cache_dataset", action="store_true", help="use monai Dataset class")
parser.add_argument("--a_min", default=-175.0, type=float, help="a_min in ScaleIntensityRanged")
parser.add_argument("--a_max", default=250.0, type=float, help="a_max in ScaleIntensityRanged")
parser.add_argument("--b_min", default=0.0, type=float, help="b_min in ScaleIntensityRanged")
parser.add_argument("--b_max", default=1.0, type=float, help="b_max in ScaleIntensityRanged")
parser.add_argument("--space_x", default=1.5, type=float, help="spacing in x direction")
parser.add_argument("--space_y", default=1.5, type=float, help="spacing in y direction")
parser.add_argument("--space_z", default=2.0, type=float, help="spacing in z direction")
parser.add_argument("--roi_x", default=96, type=int, help="roi size in x direction")
parser.add_argument("--roi_y", default=96, type=int, help="roi size in y direction")
parser.add_argument("--roi_z", default=96, type=int, help="roi size in z direction")
parser.add_argument("--dropout_rate", default=0.0, type=float, help="dropout rate")
parser.add_argument("--dropout_path_rate", default=0.0, type=float, help="drop path rate")
parser.add_argument("--RandFlipd_prob", default=0.2, type=float, help="RandFlipd aug probability")
parser.add_argument("--RandRotate90d_prob", default=0.2, type=float, help="RandRotate90d aug probability")
parser.add_argument("--RandScaleIntensityd_prob", default=0.1, type=float, help="RandScaleIntensityd aug probability")
parser.add_argument("--RandShiftIntensityd_prob", default=0.1, type=float, help="RandShiftIntensityd aug probability")
parser.add_argument("--infer_overlap", default=0.5, type=float, help="sliding window inference overlap")
parser.add_argument("--lrschedule", default="warmup_cosine", type=str, help="type of learning rate scheduler")
parser.add_argument("--warmup_epochs", default=50, type=int, help="number of warmup epochs")
parser.add_argument("--resume_ckpt", action="store_true", help="resume training from pretrained checkpoint")
parser.add_argument("--smooth_dr", default=1e-6, type=float, help="constant added to dice denominator to avoid nan")
parser.add_argument("--smooth_nr", default=0.0, type=float, help="constant added to dice numerator to avoid zero")
parser.add_argument("--use_checkpoint", action="store_true", help="use gradient checkpointing to save memory")
parser.add_argument("--spatial_dims", default=3, type=int, help="spatial dimension of input data")
parser.add_argument(
    "--pretrained_dir",
    default="./pretrained_models/fold1_f48_ep300_4gpu_dice0_9059/",
    type=str,
    help="pretrained checkpoint directory",
)
parser.add_argument("--squared_dice", action="store_true", help="use squared Dice")
parser.add_argument(
    "--dataset",
    default="brats2023",
    type=str,
    choices=["brats2021", "brats2023", "brats2024"],
    help="BraTS dataset version — controls label-to-channel mapping. "
         "brats2021: ET=label4 (original). "
         "brats2023: ET=label3. "
         "brats2024: ET=label3, RC=label4 (RC excluded from TC/WT/ET).",
)
parser.add_argument(
    "--drop_channel",
    type=int,
    default=-1,
    help="Missing-modality evaluation: after loading, zero this input channel (0–3). "
         "-1 = keep all channels. BraTS multi-file JSON order: 0=t1n, 1=t1c, 2=t2w, 3=t2f.",
)
parser.add_argument(
    "--eval_only",
    action="store_true",
    help="Run a single validation pass and exit (no training). Use with --resume_ckpt or --checkpoint.",
)
parser.add_argument(
    "--init-specialist-checkpoint",
    default=None,
    type=str,
    help="warm-start the T1c reconstruction/refinement specialist backbone",
)


def main():
    config_args, _ = parser.parse_known_args()
    if config_args.config is not None:
        config = load_experiment_config(config_args.config)
        parser.set_defaults(**config_to_argparse_defaults(config))
    args = parser.parse_args()
    if args.init_specialist_checkpoint is not None:
        recon_refine = dict(getattr(args, "t1c_recon_refine", {"enabled": True}))
        recon_refine["init_specialist_checkpoint"] = args.init_specialist_checkpoint
        args.t1c_recon_refine = recon_refine
    args.amp = not args.noamp
    args.logdir = "./runs/" + args.logdir
    if (getattr(args, "diagnostics", {}).get("crop_sampling", {}).get("enabled")
            and not args.eval_only and (args.distributed or args.batch_size != 1)):
        parser.error("Crop diagnostics require single-process training with batch_size=1")
    revised_crop_run = getattr(args, "experiment_name", None) in C4_REVISED_CROP_EXPERIMENTS
    if revised_crop_run and not args.eval_only and args.resume is None:
        if os.path.isdir(args.logdir) and os.listdir(args.logdir):
            parser.error("Revised C4 output already exists. Use --resume or choose a new --logdir.")
    finetune = getattr(args, "finetune", {"enabled": False})
    if args.resume is not None and (args.checkpoint is not None or args.resume_ckpt):
        parser.error("--resume cannot be combined with --checkpoint or --resume_ckpt")
    if finetune.get("enabled", False) and (
        args.resume_ckpt or (args.checkpoint is not None and not args.eval_only)
    ):
        parser.error(
            "finetune initialization cannot be combined with legacy checkpoint loading "
            "except for --eval_only"
        )
    if args.resume is not None and args.eval_only:
        parser.error("--resume is for continuing training; use --checkpoint for --eval_only")
    if args.distributed:
        args.ngpus_per_node = torch.cuda.device_count()
        print("Found total gpus", args.ngpus_per_node)
        args.world_size = args.ngpus_per_node * args.world_size
        mp.spawn(main_worker, nprocs=args.ngpus_per_node, args=(args,))
    else:
        main_worker(gpu=0, args=args)


def main_worker(gpu, args):
    finetune = getattr(args, "finetune", {"enabled": False})
    specialist = getattr(args, "specialist", {"enabled": False})
    specialist_enabled = specialist.get("enabled", False)
    if specialist_enabled:
        if args.in_channels != 3 or args.out_channels != 3:
            raise ValueError("3-channel specialist requires in_channels=3 and out_channels=3")
        source_modalities = ["t1n", "t1c", "t2w", "t2f"]
        excluded_modality = specialist.get("excluded_modality")
        expected_modalities = [name for name in source_modalities if name != excluded_modality]
        if excluded_modality not in source_modalities or specialist.get("input_modalities") != expected_modalities:
            raise ValueError(
                f"3-channel specialist excluding {excluded_modality} requires channel order {expected_modalities}"
            )
        if getattr(args, "missing_modality", {}).get("enabled", False):
            raise ValueError("3-channel specialist must not enable modality dropout")
        # A fresh specialist run must not import weights from another model.
        # ``--resume`` is different: it restores this experiment's own full
        # training state, whose identity is checked by load_training_checkpoint.
        if not args.eval_only and (args.checkpoint is not None or args.resume_ckpt):
            raise ValueError("3-channel specialist training must initialize from scratch")
    if args.distributed:
        torch.multiprocessing.set_start_method("fork", force=True)
    np.set_printoptions(formatter={"float": "{: 0.3f}".format}, suppress=True)
    args.gpu = gpu
    if args.distributed:
        args.rank = args.rank * args.ngpus_per_node + gpu
        dist.init_process_group(
            backend=args.dist_backend, init_method=args.dist_url, world_size=args.world_size, rank=args.rank
        )
    _enable_run_logging(args)
    if args.seed is not None:
        process_seed = args.seed + (args.rank if args.distributed else 0)
        random.seed(process_seed)
        np.random.seed(process_seed)
        torch.manual_seed(process_seed)
    torch.cuda.set_device(args.gpu)
    if args.seed is not None:
        torch.cuda.manual_seed_all(process_seed)
    torch.backends.cudnn.benchmark = True
    args.test_mode = False
    if args.drop_channel >= 0 and args.drop_channel >= args.in_channels:
        raise ValueError(f"--drop_channel ({args.drop_channel}) must be < --in_channels ({args.in_channels})")
    loader = get_loader(args)
    print(args.rank, " gpu", args.gpu)
    if args.rank == 0:
        log_experiment_config(args)
        if args.config is not None:
            save_resolved_config(args)
        print("Batch size is:", args.batch_size, "epochs", args.max_epochs)
    inf_size = [args.roi_x, args.roi_y, args.roi_z]
    pretrained_dir = args.pretrained_dir
    model_name = args.pretrained_model_name
    pretrained_pth = os.path.join(pretrained_dir, model_name)

    model = build_model(args)
    if specialist_enabled and model.swinViT.patch_embed.proj.in_channels != 3:
        raise RuntimeError("Constructed specialist model does not have a three-channel patch embedding")
    teacher = None

    oracle_config = getattr(args, "oracle_evaluation", {"enabled": False})
    if oracle_config.get("enabled", False):
        if not args.eval_only:
            raise AssertionError("Oracle evaluation is an evaluation-only diagnostic.")
        if args.distributed:
            raise ValueError("Oracle evaluation currently requires a single process/GPU")
        student_checkpoint = load_model_weights(
            oracle_config["student_checkpoint"], model, fold=args.fold, role="oracle student"
        )
        saved_student_state = student_checkpoint.get(
            "state_dict", student_checkpoint.get("model_state_dict", {})
        )
        saved_student_keys = {
            key.removeprefix("module.").removeprefix("backbone.")
            for key in saved_student_state
        }
        if saved_student_keys != set(model.state_dict()):
            raise RuntimeError("Oracle student checkpoint does not exactly match the model state_dict")
        compensation_enabled = getattr(args, "feature_compensation", {}).get("enabled", False)
        if args.feature_size == 48 and compensation_enabled:
            parameter_count = sum(parameter.numel() for parameter in model.parameters())
            if parameter_count != 63_373_893:
                raise RuntimeError(f"Unexpected B4c parameter count: {parameter_count}")
        model.cuda(args.gpu)
        teacher_modes = set(oracle_config["modes"]) - {"no_comp", "learned_comp"}
        localization_enabled = oracle_config.get("localization", {}).get("enabled", False)
        if teacher_modes or localization_enabled:
            teacher = build_model(args, use_checkpoint=False, feature_compensation=False, multi_scale_compensation=False)
            load_model_weights(
                oracle_config["teacher_checkpoint"], teacher, fold=args.fold, role="B0 oracle teacher"
            )
            teacher.requires_grad_(False)
            teacher.eval()
            teacher.cuda(args.gpu)
        post_sigmoid = Activations(sigmoid=True)
        post_pred = AsDiscrete(argmax=False, threshold=0.5)
        dice_acc = DiceMetric(
            include_background=True, reduction=MetricReduction.MEAN_BATCH, get_not_nans=True
        )
        from oracle_evaluator import run_oracle_evaluation

        return run_oracle_evaluation(
            model, teacher, loader[1], dice_acc, args, post_sigmoid, post_pred
        )

    if args.eval_only and not args.resume_ckpt and args.checkpoint is None and not finetune.get("enabled", False):
        raise ValueError("--eval_only requires weights: set --resume_ckpt (and --pretrained_dir/--pretrained_model_name) or --checkpoint")

    if args.resume_ckpt:
        model_dict = load_checkpoint_file(pretrained_pth)["state_dict"]
        model.load_state_dict(model_dict)
        print("Using pretrained weights")

    if args.squared_dice:
        dice_loss = DiceLoss(
            to_onehot_y=False, sigmoid=True, squared_pred=True, smooth_nr=args.smooth_nr, smooth_dr=args.smooth_dr
        )
    else:
        dice_loss = DiceLoss(to_onehot_y=False, sigmoid=True)
    post_sigmoid = Activations(sigmoid=True)
    post_pred = AsDiscrete(argmax=False, threshold=0.5)
    dice_acc = DiceMetric(include_background=True, reduction=MetricReduction.MEAN_BATCH, get_not_nans=True)
    model_inferer = partial(
        sliding_window_inference,
        roi_size=inf_size,
        sw_batch_size=args.sw_batch_size,
        predictor=model,
        overlap=args.infer_overlap,
    )
    pytorch_total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Total parameters count", pytorch_total_params)
    if specialist_enabled and not args.eval_only:
        recon_refine = getattr(args, "t1c_recon_refine", {"enabled": False})
        initialization = (
            "resume full training state"
            if args.resume is not None
            else (
                "specialist warm-start checkpoint"
                if recon_refine.get("enabled", False)
                and recon_refine.get("init_specialist_checkpoint")
                else ("epoch-279 specialist checkpoint" if finetune.get("enabled", False) else "from scratch")
            )
        )
        print("Model initialization:", initialization)
        print("Modality dropout: disabled")
        print("Teacher/KD/compensation/B6: disabled")

    start_epoch = 0
    resumed_best_acc = None
    resumed_best_epoch = None

    b6_config = getattr(args, "b6", {"enabled": False})
    if b6_config.get("enabled", False) and args.resume is None and args.checkpoint is None:
        load_model_weights(
            b6_config["checkpoint"], model, fold=args.fold, role="B6a frozen B1-weighted backbone"
        )

    if finetune.get("enabled", False) and args.resume is None and args.checkpoint is None:
        initialization_checkpoint = load_model_weights(
            finetune["checkpoint"], model, fold=args.fold, role="fine-tuning student"
        )
        if specialist_enabled:
            checkpoint_epoch = initialization_checkpoint.get("epoch")
            if checkpoint_epoch is None:
                checkpoint_epoch = initialization_checkpoint.get("training_args", {}).get("epoch")
            if checkpoint_epoch is None or int(checkpoint_epoch) != int(finetune.get("required_epoch", 279)):
                raise ValueError(
                    "Specialist fine-tuning requires checkpoint epoch {}, got {}".format(
                        finetune.get("required_epoch", 279), checkpoint_epoch
                    )
                )
            checkpoint_score = initialization_checkpoint.get(
                "best_acc", initialization_checkpoint.get("best_metric")
            )
            expected_score = 0.4121016412973404
            if checkpoint_score is None or not np.isclose(
                float(checkpoint_score), expected_score, rtol=0.0, atol=1e-10
            ):
                raise ValueError(
                    "Specialist fine-tuning requires epoch-279 ET/TC score {:.10f}, got {}".format(
                        expected_score, checkpoint_score
                    )
                )
        if finetune.get("train_all_parameters", False):
            model.requires_grad_(True)
        if getattr(args, "experiment_name", None) == "b1_t1c_focused_50_50":
            total_parameters = sum(parameter.numel() for parameter in model.parameters())
            trainable_parameters = sum(
                parameter.numel() for parameter in model.parameters() if parameter.requires_grad
            )
            if trainable_parameters != total_parameters:
                raise RuntimeError("T1c-focused fine-tuning requires every student parameter to be trainable")
            print("Loaded B1-weighted pretrained weights.")
            print("Starting fresh fine-tuning.")
            print("All student parameters are trainable.")
            print("Total student parameters:", total_parameters)
            print("Trainable student parameters:", trainable_parameters)
        else:
            print("Fine-tuning starts at epoch 0 with a fresh optimizer and scheduler")
            if specialist_enabled:
                trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
                total = sum(parameter.numel() for parameter in model.parameters())
                if trainable != total:
                    raise RuntimeError("Specialist fine-tuning requires every parameter to be trainable")
                print("Loaded epoch-279 3-channel specialist checkpoint.")
                print("All segmentation backbone parameters are trainable.")
                if getattr(args, "lesion_presence", {}).get("enabled", False):
                    print("Only presence_head.* parameters were absent and initialized from scratch.")
                    print("Presence feature channels:", model.presence_feature_channels)
                    print("Presence head: AdaptiveAvgPool3d(1) -> Linear(C,128) -> GELU -> Dropout(0.1) -> Linear(128,2)")
    elif finetune.get("enabled", False) and args.resume is not None:
        print("Explicit resume: skipping fine-tuning initialization checkpoint")
    elif finetune.get("enabled", False) and args.checkpoint is not None:
        print("Eval-only checkpoint load: skipping fine-tuning initialization checkpoint")

    recon_refine_config = getattr(args, "t1c_recon_refine", {"enabled": False})
    if recon_refine_config.get("enabled", False) and not args.eval_only:
        warm_start_checkpoint = None
        if (
            recon_refine_config.get("init_specialist_checkpoint")
            and args.resume is None
            and args.checkpoint is None
        ):
            warm_start_checkpoint = load_model_weights(
                recon_refine_config["init_specialist_checkpoint"],
                model,
                fold=args.fold,
                role="T1c reconstruction/refinement specialist warm start",
            )
        reconstruction_init_checkpoint = recon_refine_config.get(
            "reconstruction_init_checkpoint"
        )
        if (
            reconstruction_init_checkpoint
            and args.resume is None
            and args.checkpoint is None
        ):
            load_reconstruction_branch_weights(
                reconstruction_init_checkpoint, model, fold=args.fold
            )
        freeze_specialist = recon_refine_config.get("freeze_pretrained_specialist", False)
        if freeze_specialist:
            reconstruction_enabled = recon_refine_config.get(
                "enable_t1c_reconstruction", False
            )
            refinement_enabled = recon_refine_config.get("enable_refinement", False)
            for name, parameter in model.named_parameters():
                is_reconstruction = name.startswith(("t1c_decoder", "t1c_out_"))
                is_refinement = name.startswith("refinement_")
                parameter.requires_grad_(
                    (reconstruction_enabled and is_reconstruction)
                    or (refinement_enabled and is_refinement)
                )
        total_parameters = sum(parameter.numel() for parameter in model.parameters())
        trainable_parameters = sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        )
        reconstruction_parameters = sum(
            parameter.numel()
            for name, parameter in model.named_parameters()
            if name.startswith(("t1c_decoder", "t1c_out_"))
        )
        refinement_parameters = sum(
            parameter.numel()
            for name, parameter in model.named_parameters()
            if name.startswith("refinement_")
        )
        baseline_parameters = total_parameters - reconstruction_parameters - refinement_parameters
        added_parameters = reconstruction_parameters + refinement_parameters
        frozen_parameters = total_parameters - trainable_parameters
        print(
            "Baseline checkpoint path:",
            recon_refine_config.get("init_specialist_checkpoint", "training from scratch"),
        )
        if warm_start_checkpoint is not None:
            print("Checkpoint epoch:", warm_start_checkpoint.get("epoch", "unknown"))
            print(
                "Checkpoint best metric:",
                warm_start_checkpoint.get(
                    "best_acc", warm_start_checkpoint.get("best_metric", "unknown")
                ),
            )
            print("Parameters loaded:", baseline_parameters)
            print("Parameters newly initialized:", added_parameters)
            initialized_groups = []
            if reconstruction_parameters:
                initialized_groups.append("T1c reconstruction decoder")
            if refinement_parameters:
                initialized_groups.append("ET/TC refinement branch")
            print("Newly initialized module groups:", ", ".join(initialized_groups))
        print("Total parameters:", total_parameters)
        print("Frozen parameters:", frozen_parameters)
        print("Trainable parameters:", trainable_parameters)
        print("Frozen percentage: {:.4f}%".format(100.0 * frozen_parameters / total_parameters))
        print("Trainable percentage: {:.4f}%".format(100.0 * trainable_parameters / total_parameters))
        print("Baseline specialist parameters:", baseline_parameters)
        print("Added parameters:", added_parameters)
        print("Reconstruction decoder parameters:", reconstruction_parameters)
        print("Refinement branch parameters:", refinement_parameters)
        print("Projection/fusion parameters:", 0)
        if recon_refine_config.get("use_reconstruction_features_for_refinement", False):
            print("Refinement fusion: direct concat 48(seg) + 48(recon) + 3(probabilities)")
        print(
            "Freeze pretrained specialist:",
            "enabled" if freeze_specialist else "disabled",
        )
        if freeze_specialist:
            print("Frozen module groups:")
            print("- Swin encoder")
            print("- segmentation decoder")
            print("- segmentation head")
            print("Trainable module groups:")
            if reconstruction_parameters:
                print("- T1c reconstruction decoder")
            if refinement_parameters:
                print("- ET/TC refinement branch")

    latent_config = getattr(args, "latent_t1c_completion", {"enabled": False})
    if latent_config.get("enabled", False) and not args.eval_only:
        residual_teacher_config = latent_config.get("teacher")
        teacher_checkpoint = (
            residual_teacher_config["checkpoint"]
            if residual_teacher_config is not None
            else latent_config["teacher_checkpoint"]
        )
        if args.resume is None and args.checkpoint is None:
            load_model_weights(
                latent_config["specialist_checkpoint"],
                model,
                fold=args.fold,
                role="latent T1c frozen specialist warm start",
            )
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(
                name.startswith(("latent_mappers.", "latent_fusions."))
            )
        total_parameters = sum(parameter.numel() for parameter in model.parameters())
        trainable_parameters = sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        )
        mapper_counts = {
            scale: sum(parameter.numel() for parameter in model.latent_mappers[scale].parameters())
            for scale in ("24", "48", "96")
        }
        fusion_counts = {
            scale: sum(parameter.numel() for parameter in model.latent_fusions[scale].parameters())
            for scale in ("24", "48", "96")
        }
        print("Latent T1c completion enabled")
        print("Latent mapper architecture:", model.latent_mapper_architecture)
        print("Specialist checkpoint:", latent_config["specialist_checkpoint"])
        print("Total model parameters:", total_parameters)
        print("Baseline specialist parameters:", total_parameters - trainable_parameters)
        print("Student trainable parameters:", trainable_parameters)
        print("Student frozen parameters:", total_parameters - trainable_parameters)
        for scale in ("24", "48", "96"):
            mapper = model.latent_mappers[scale]
            if model.latent_mapper_architecture in {
                "swin_windowed", "hierarchical_uncertainty_region"
            }:
                print(f"Scale {scale} architecture:")
                print("  input channels:", mapper.in_channels)
                print("  cross-scale input channels:", getattr(mapper, "context_channels", 0))
                print("  hidden channels:", mapper.hidden_channels)
                print("  output channels:", mapper.out_channels)
                print("  transformer blocks:", mapper.depth)
                print("  attention heads:", mapper.num_heads)
                print("  window size:", "x".join(str(value) for value in mapper.window_size))
                print("  FFN expansion ratio:", mapper.mlp_ratio)
                print("  gradient checkpointing:", mapper.use_checkpoint)
                print("  checkpoint mode: non-reentrant complete-layer")
            print(f"Scale {scale} latent completion parameters:", mapper_counts[scale])
            print(f"Scale {scale} gated fusion parameters:", fusion_counts[scale])
            fusion = model.latent_fusions[scale]
            projection_parameters = sum(
                parameter.numel()
                for module in (
                    mapper.input_projection,
                    mapper.output_projection,
                    fusion.pseudo_projection,
                )
                for parameter in module.parameters()
            )
            print(f"Scale {scale} projection parameters:", projection_parameters)
            if model.latent_mapper_architecture == "hierarchical_uncertainty_region":
                cross_scale_parameters = 0
                if mapper.context_projection is not None:
                    cross_scale_parameters = sum(
                        p.numel()
                        for module in (mapper.context_projection, mapper.fusion_projection)
                        for p in module.parameters()
                    )
                print(f"Scale {scale} cross-scale projection parameters:", cross_scale_parameters)
                print(
                    f"Scale {scale} uncertainty parameters:",
                    sum(p.numel() for p in fusion.uncertainty_head.parameters()),
                )
                print(
                    f"Scale {scale} region-head parameters:",
                    sum(p.numel() for p in fusion.region_head.parameters()),
                )
                print(f"Scale {scale} alpha initialization:", float(fusion.alpha.detach()))
        if latent_config.get("fusion", {}).get("mode") == "region_enhanced":
            print("Fusion mode: region-enhanced residual fusion")
            print(
                "Formula: correction = alpha * reliability * "
                "(1 + beta_region * region_attention) * pseudo_projection"
            )
            print("alpha initialization:", float(latent_config["alpha_init"]))
            print("beta_region:", float(latent_config["beta_region"]))
            print("latent magnitude loss: enabled")
            print("lambda_mag:", float(latent_config["lambda_mag"]))
        print("Total new trainable parameters:", trainable_parameters)
        if model.latent_mapper_architecture in {
            "swin_windowed", "hierarchical_uncertainty_region"
        } and not (
            5_000_000 <= trainable_parameters <= 25_000_000
        ):
            raise RuntimeError(
                "Windowed latent mapper capacity is outside the required 5M-25M range: "
                f"{trainable_parameters}"
            )
        print("Trainable percentage: {:.4f}%".format(100.0 * trainable_parameters / total_parameters))
        print("Frozen percentage: {:.4f}%".format(100.0 * (total_parameters - trainable_parameters) / total_parameters))

    if args.checkpoint is not None:
        checkpoint = load_checkpoint_file(args.checkpoint)
        from collections import OrderedDict

        new_state_dict = OrderedDict()
        for k, v in checkpoint["state_dict"].items():
            new_state_dict[k.replace("backbone.", "")] = v
        model.load_state_dict(new_state_dict, strict=False)
        if "epoch" in checkpoint:
            start_epoch = checkpoint["epoch"]
        best_acc = checkpoint.get("best_acc", 0)
        print("=> loaded checkpoint '{}' (epoch {}) (bestacc {})".format(args.checkpoint, start_epoch, best_acc))

    model.cuda(args.gpu)

    kd_config = getattr(args, "knowledge_distillation", {"enabled": False})
    feature_kd_config = getattr(args, "feature_kd", {"enabled": False})
    compensation_config = getattr(args, "feature_compensation", {"enabled": False})
    multi_config = getattr(args, "multi_scale_compensation", {"enabled": False})
    cross_config = getattr(args, "cross_scale_compensation", {"enabled": False})
    b6_config = getattr(args, "b6", {"enabled": False})
    cross_segmentation_only = cross_config.get("enabled", False) and cross_config.get(
        "mode", "residual_distillation"
    ) == "segmentation_only"
    if cross_config.get("enabled", False):
        model.freeze_backbone()
    if b6_config.get("enabled", False):
        model.freeze_backbone()
        total_parameters = sum(parameter.numel() for parameter in model.parameters())
        correction_parameters = sum(parameter.numel() for parameter in model.correction_head.parameters())
        frozen_parameters = total_parameters - correction_parameters
        trainable_ids = {id(parameter) for parameter in model.correction_head.parameters()}
        if any(parameter.requires_grad != (id(parameter) in trainable_ids) for parameter in model.parameters()):
            raise RuntimeError("Only B6a correction-head parameters may be trainable")
        print("B6a frozen B1-weighted residual correction enabled")
        print("Total parameters:", total_parameters)
        print("Frozen B1 parameters:", frozen_parameters)
        print("Trainable correction-head parameters:", correction_parameters)
        print(
            "Feature tensor: encoder1(x_in) / enc0 shape",
            (args.batch_size, args.feature_size, args.roi_x, args.roi_y, args.roi_z),
        )
        print("Correction head: Conv3d 48->32->32->16 (3x3) -> 2 (1x1)")
        print(
            "Objective: Dice(TC,ET) + {:.3g}*BCE(TC,ET) + {:.3g}*mean(delta^2)".format(
                float(b6_config.get("bce_weight", 0.5)),
                float(b6_config.get("delta_reg_weight", 1e-4)),
            )
        )
        print("Teacher: disabled")
    if kd_config.get("enabled", False):
        active_kd_config = kd_config
    elif feature_kd_config.get("enabled", False):
        active_kd_config = feature_kd_config
    elif compensation_config.get("enabled", False):
        active_kd_config = compensation_config
    elif multi_config.get("enabled", False):
        active_kd_config = multi_config
    else:
        active_kd_config = cross_config
    # The teacher is training-only. Eval-only B4c uses the saved student and
    # compensation weights and must not load or construct a teacher.
    if (
        active_kd_config.get("enabled", False)
        and not cross_segmentation_only
        and not args.eval_only
    ):
        teacher = build_model(
            args,
            use_checkpoint=False,
            feature_compensation=False,
            multi_scale_compensation=False,
            cross_scale_compensation=False,
            b6=False,
        )
        load_model_weights(active_kd_config["teacher_checkpoint"], teacher, fold=args.fold, role="KD teacher")
        teacher.requires_grad_(False)
        teacher.eval()
        teacher.cuda(args.gpu)
        if any(parameter.requires_grad for parameter in teacher.parameters()):
            raise RuntimeError("KD teacher must be fully frozen")
        student_parameters = sum(parameter.numel() for parameter in model.parameters())
        teacher_parameters = sum(parameter.numel() for parameter in teacher.parameters())
        compensation_modules = [
            getattr(model, name)
            for name in (
                "feature_compensation", "comp_24", "comp_48", "comp_96", "cross_scale_compensator"
            )
            if hasattr(model, name)
        ]
        compensation_parameters = sum(
            parameter.numel() for module in compensation_modules for parameter in module.parameters()
        )
        if student_parameters - compensation_parameters != teacher_parameters:
            raise RuntimeError("Student backbone and B0 teacher architectures do not match")
        print("Frozen KD teacher parameters:", teacher_parameters)
        if feature_kd_config.get("enabled", False):
            feature_shape = (
                args.batch_size,
                args.feature_size * 16,
                args.roi_x // 32,
                args.roi_y // 32,
                args.roi_z // 32,
            )
            print("B4b feature KD enabled")
            print("Selected feature level:", DEEPEST_ENCODER_FEATURE_LEVEL)
            print("Selected feature tensor:", DEEPEST_ENCODER_FEATURE_TENSOR)
            print("Teacher feature shape:", feature_shape)
            print("Student feature shape:", feature_shape)
            print("lambda_feat:", float(feature_kd_config["lambda_feat"]))
            print("Output/logit KD disabled")
        if compensation_config.get("enabled", False):
            feature_shape = (
                args.batch_size,
                args.feature_size * 16,
                args.roi_x // 32,
                args.roi_y // 32,
                args.roi_z // 32,
            )
            print("B4c feature compensation enabled")
            print("Selected feature level:", DEEPEST_ENCODER_FEATURE_LEVEL)
            print("Selected feature tensor:", DEEPEST_ENCODER_FEATURE_TENSOR)
            print("Teacher feature shape:", feature_shape)
            print("Student feature shape:", feature_shape)
            print("Compensation input shape:", feature_shape)
            print("Compensation output shape:", feature_shape)
            print("lambda_delta:", float(compensation_config["lambda_delta"]))
            print("Output/logit KD disabled")
            print("B4b feature KD disabled")
            print("Compensation parameters:", compensation_parameters)
            print("Total model/trainable parameters:", student_parameters)
        if multi_config.get("enabled", False):
            scale_shapes = {
                "24": (args.batch_size, args.feature_size * 2, args.roi_x // 4, args.roi_y // 4, args.roi_z // 4),
                "48": (args.batch_size, args.feature_size, args.roi_x // 2, args.roi_y // 2, args.roi_z // 2),
                "96": (args.batch_size, args.feature_size, args.roi_x, args.roi_y, args.roi_z),
            }
            print("B5 selective multi-scale compensation enabled (T1c only)")
            for scale in ("24", "48", "96"):
                module = getattr(model, f"comp_{scale}")
                count = sum(parameter.numel() for parameter in module.parameters())
                print(f"Scale {scale} feature shape: {scale_shapes[scale]}; parameters: {count}")
            print("Scale weights: 24=0.40, 48=0.26, 96=1.00")
            print("lambda_delta:", float(multi_config["lambda_delta"]))
            print("Compensation parameters:", compensation_parameters)
            if compensation_parameters != 28_224:
                raise RuntimeError(f"Unexpected B5 compensation parameter count: {compensation_parameters}")
            print("Total model/trainable parameters:", student_parameters)
            print("Teacher is training-only; output/logit and direct feature KD are disabled")
        if cross_config.get("enabled", False):
            compensator = model.cross_scale_compensator
            total_parameters = sum(parameter.numel() for parameter in model.parameters())
            trainable_parameters = sum(
                parameter.numel() for parameter in model.parameters() if parameter.requires_grad
            )
            frozen_student_parameters = total_parameters - trainable_parameters
            component_counts = {
                "24^3 stage": sum(p.numel() for p in compensator.stage24.parameters()),
                "48^3 stage": sum(p.numel() for p in compensator.stage48.parameters()),
                "96^3 stage": sum(p.numel() for p in compensator.stage96.parameters()),
                "head24": sum(p.numel() for p in compensator.head24.parameters()),
                "head48": sum(p.numel() for p in compensator.head48.parameters()),
                "head96": sum(p.numel() for p in compensator.head96.parameters()),
            }
            trainable_ids = {id(parameter) for parameter in compensator.parameters()}
            if any(
                parameter.requires_grad != (id(parameter) in trainable_ids)
                for parameter in model.parameters()
            ):
                raise RuntimeError("Every trainable parameter must belong to the cross-scale compensator")
            print("Frozen cross-scale spatial compensation enabled (exact no-T1c only)")
            print("Total model parameters:", total_parameters)
            print("Frozen student parameters:", frozen_student_parameters)
            print("Trainable compensator parameters:", trainable_parameters)
            for name, count in component_counts.items():
                print(f"  {name} parameters: {count}")
            print("Total compensation parameter count:", sum(component_counts.values()))
            print("Hierarchy: H24 -> H48 -> H96")
            print("Teacher is fully frozen and training-only")

    if latent_config.get("enabled", False) and not args.eval_only:
        teacher_args = copy.copy(args)
        teacher_args.in_channels = 4
        teacher_args.specialist = {"enabled": False}
        teacher_args.t1c_recon_refine = {"enabled": False}
        teacher_args.latent_t1c_completion = {"enabled": False}
        teacher = build_model(
            teacher_args,
            use_checkpoint=False,
            feature_compensation=False,
            multi_scale_compensation=False,
            cross_scale_compensation=False,
            b6=False,
        )
        load_model_weights(
            teacher_checkpoint, teacher, fold=args.fold, role="latent feature teacher"
        )
        teacher.requires_grad_(False)
        teacher.eval()
        teacher.cuda(args.gpu)
        print("Frozen full-modality teacher parameters:", sum(p.numel() for p in teacher.parameters()))
        if latent_config.get("architecture") == "hierarchical_uncertainty_region":
            if residual_teacher_config is not None:
                print("Teacher type: B1 T1c contribution residual teacher")
                print("Teacher checkpoint:", teacher_checkpoint)
                print("Teacher full condition: [T1n,T1c,T2w,T2f]")
                print("Teacher missing condition: [T1n,0,T2w,T2f]")
                print("Teacher latent target: F_full - F_noT1c")
                print("Teacher checkpoint metadata limitation: fold/training masks are not embedded")
                print("Teacher frozen parameters:", sum(p.numel() for p in teacher.parameters()))
                print("Teacher gradients: disabled")
            else:
                teacher_config = latent_config["t1c_teacher"]
                print("T1c teacher branch type:", teacher_config["type"])
                print("T1c teacher initialization:", teacher_config["initialization"])
                print("T1c teacher adapter parameters: 0")
                print("T1c teacher adapter trainable parameters: 0")
                print("T1c teacher backbone status: frozen")

    if cross_segmentation_only:
        compensator = model.cross_scale_compensator
        total_parameters = sum(parameter.numel() for parameter in model.parameters())
        trainable_parameters = sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        )
        frozen_student_parameters = total_parameters - trainable_parameters
        component_counts = {
            "24^3 stage": sum(p.numel() for p in compensator.stage24.parameters()),
            "48^3 stage": sum(p.numel() for p in compensator.stage48.parameters()),
            "96^3 stage": sum(p.numel() for p in compensator.stage96.parameters()),
            "head24": sum(p.numel() for p in compensator.head24.parameters()),
            "head48": sum(p.numel() for p in compensator.head48.parameters()),
            "head96": sum(p.numel() for p in compensator.head96.parameters()),
        }
        trainable_ids = {id(parameter) for parameter in compensator.parameters()}
        if any(
            parameter.requires_grad != (id(parameter) in trainable_ids)
            for parameter in model.parameters()
        ):
            raise RuntimeError("Every trainable parameter must belong to the cross-scale compensator")
        print("Segmentation-only cross-scale compensation enabled (exact no-T1c only)")
        print("Total model parameters:", total_parameters)
        print("Frozen B1 parameters:", frozen_student_parameters)
        print("Trainable compensator parameters:", trainable_parameters)
        for name, count in component_counts.items():
            print(f"  {name} parameters: {count}")
        print("Total compensator parameter count:", sum(component_counts.values()))
        print("Hierarchy: H24 -> H48 -> H96")
        print("Teacher: disabled (not instantiated)")
        print("Objective: segmentation loss only")

    if args.distributed:
        torch.cuda.set_device(args.gpu)
        if args.norm_name == "batch":
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model.cuda(args.gpu)
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[args.gpu],
            output_device=args.gpu,
            find_unused_parameters=(
                getattr(args, "feature_compensation", {}).get("enabled", False)
                or getattr(args, "multi_scale_compensation", {}).get("enabled", False)
                or getattr(args, "cross_scale_compensation", {}).get("enabled", False)
                or getattr(args, "b6", {}).get("enabled", False)
                or getattr(args, "t1c_recon_refine", {}).get("enabled", False)
                or getattr(args, "latent_t1c_completion", {}).get("enabled", False)
                or getattr(args, "contrastive", {}).get("enabled", False)
            ),
        )
    if latent_config.get("enabled", False):
        unwrapped_model = model.module if hasattr(model, "module") else model
        optimized_parameters = [
            {"params": list(unwrapped_model.latent_mappers.parameters()), "lr": args.optim_lr},
            {"params": list(unwrapped_model.latent_fusions.parameters()), "lr": args.optim_lr},
        ]
    else:
        optimized_parameters = (
        [parameter for parameter in model.parameters() if parameter.requires_grad]
        if (
            cross_config.get("enabled", False)
            or b6_config.get("enabled", False)
            or recon_refine_config.get("freeze_pretrained_specialist", False)
        )
        else model.parameters()
        )
    if args.optim_name == "adam":
        optimizer = torch.optim.Adam(optimized_parameters, lr=args.optim_lr, weight_decay=args.reg_weight)
    elif args.optim_name == "adamw":
        optimizer = torch.optim.AdamW(optimized_parameters, lr=args.optim_lr, weight_decay=args.reg_weight)
    elif args.optim_name == "sgd":
        optimizer = torch.optim.SGD(
            optimized_parameters, lr=args.optim_lr, momentum=args.momentum, nesterov=True, weight_decay=args.reg_weight
        )
    else:
        raise ValueError("Unsupported Optimization Procedure: " + str(args.optim_name))
    if teacher is not None:
        optimized_ids = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
        if any(id(parameter) in optimized_ids for parameter in teacher.parameters()):
            raise RuntimeError("KD teacher parameters must not be included in the optimizer")
    if cross_config.get("enabled", False):
        optimized_ids = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
        expected_ids = {
            id(parameter)
            for parameter in (model.module if hasattr(model, "module") else model)
            .cross_scale_compensator.parameters()
        }
        if optimized_ids != expected_ids:
            raise RuntimeError("Optimizer must contain only cross-scale compensator parameters")
    if b6_config.get("enabled", False):
        optimized_ids = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
        expected_ids = {
            id(parameter)
            for parameter in (model.module if hasattr(model, "module") else model).correction_head.parameters()
        }
        if optimized_ids != expected_ids:
            raise RuntimeError("Optimizer must contain only B6a correction-head parameters")
    if recon_refine_config.get("freeze_pretrained_specialist", False):
        optimized_ids = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
        expected_ids = {
            id(parameter) for parameter in model.parameters() if parameter.requires_grad
        }
        if optimized_ids != expected_ids:
            raise RuntimeError("Frozen-specialist optimizer must contain only trainable branch parameters")
    if latent_config.get("enabled", False):
        unwrapped_model = model.module if hasattr(model, "module") else model
        optimized_ids = {
            id(parameter) for group in optimizer.param_groups for parameter in group["params"]
        }
        expected_ids = {
            id(parameter)
            for module in (unwrapped_model.latent_mappers, unwrapped_model.latent_fusions)
            for parameter in module.parameters()
            if parameter.requires_grad
        }
        if optimized_ids != expected_ids:
            raise RuntimeError(
                "Latent optimizer must contain only completion and gated-fusion parameters"
            )

    if args.lrschedule == "warmup_cosine":
        scheduler = LinearWarmupCosineAnnealingLR(
            optimizer, warmup_epochs=args.warmup_epochs, max_epochs=args.max_epochs
        )
    elif args.lrschedule == "cosine_anneal":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.max_epochs)
        if args.checkpoint is not None:
            scheduler.step(epoch=start_epoch)
    else:
        scheduler = None

    if (
        getattr(args, "experiment_name", None) == "b1_t1c_focused_50_50"
        and args.resume is None
        and args.checkpoint is None
    ):
        print("Optimizer and scheduler initialized from scratch.")

    scaler = GradScaler() if args.amp else None
    if args.resume is not None:
        resume_state = load_training_checkpoint(args.resume, model, optimizer, scheduler, scaler, args)
        start_epoch = resume_state["start_epoch"]
        resumed_best_acc = resume_state["best_metric"]
        resumed_best_epoch = resume_state["best_epoch"]
    elif getattr(args, "experiment_name", None) in C4_REVISED_CROP_EXPERIMENTS:
        # Match the initial data-order RNG in both arms after model construction.
        torch.manual_seed(process_seed)

    semantic_classes = ["Dice_Val_TC", "Dice_Val_WT", "Dice_Val_ET"]

    accuracy = run_training(
        model=model,
        train_loader=loader[0],
        val_loader=loader[1],
        optimizer=optimizer,
        loss_func=dice_loss,
        acc_func=dice_acc,
        args=args,
        model_inferer=model_inferer,
        scheduler=scheduler,
        scaler=scaler,
        start_epoch=start_epoch,
        initial_best_metric=resumed_best_acc,
        initial_best_epoch=resumed_best_epoch,
        post_sigmoid=post_sigmoid,
        post_pred=post_pred,
        semantic_classes=semantic_classes,
        teacher=teacher,
    )
    return accuracy


if __name__ == "__main__":
    main()
