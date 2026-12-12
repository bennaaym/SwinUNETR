"""Training-state checkpoints used to resume an interrupted run."""

import os
import random
import re
import warnings
from collections import OrderedDict

import numpy as np
import torch


def _model_state_dict(model, distributed):
    return model.module.state_dict() if distributed else model.state_dict()


def _checkpoint_args(args):
    """Return the simple argparse values useful for auditing a resumed run."""
    excluded = {"gpu", "ngpus_per_node"}
    return {key: value for key, value in vars(args).items() if key not in excluded}


def build_training_checkpoint(model, optimizer, scheduler, scaler, epoch, best_metric, best_epoch, args):
    """Build state for an epoch that has completed, including its scheduler step."""
    return {
        "checkpoint_version": 1,
        "epoch": int(epoch),
        "model_state_dict": _model_state_dict(model, args.distributed),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "best_metric": float(best_metric),
        "best_epoch": int(best_epoch),
        "fold": getattr(args, "fold", None),
        "experiment": getattr(args, "experiment_name", None),
        "amp_enabled": bool(args.amp),
        "training_args": _checkpoint_args(args),
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def atomic_save_checkpoint(checkpoint, path):
    """Write a checkpoint beside its destination, then atomically replace it."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    temporary_path = path + ".tmp"
    try:
        torch.save(checkpoint, temporary_path)
        with open(temporary_path, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


def save_training_checkpoint(model, optimizer, scheduler, scaler, epoch, best_metric, best_epoch, args):
    """Atomically update the single latest completed-epoch checkpoint."""
    path = os.path.join(args.logdir, "checkpoint_latest.pt")
    checkpoint = build_training_checkpoint(
        model, optimizer, scheduler, scaler, epoch, best_metric, best_epoch, args
    )
    atomic_save_checkpoint(checkpoint, path)
    print("Saved resume checkpoint:")
    print("  path:", path)
    print("  completed epoch:", epoch)


def export_inference_only_specialist(model, path, epoch=None, best_metric=None, fold=None):
    """Export only stock specialist parameters from a C4 model.

    The resulting ``state_dict`` is directly loadable by the original
    three-channel SwinUNETR inference configuration.
    """
    auxiliary_prefixes = ("prototype_head.", "supcon_head.", "prototype_loss.")
    state = _model_state_dict(model, hasattr(model, "module"))
    inference_state = OrderedDict(
        (key, value.detach().cpu())
        for key, value in state.items()
        if not key.startswith(auxiliary_prefixes)
    )
    if len(inference_state) == len(state):
        raise ValueError("model contains no C4 auxiliary state to export")
    checkpoint = {
        "checkpoint_version": 1,
        "state_dict": inference_state,
        "epoch": epoch,
        "best_acc": best_metric,
        "fold": fold,
        "inference_only": True,
        "source_experiment": "c4_proto_supcon_hardmining",
    }
    atomic_save_checkpoint(checkpoint, path)
    return path


def load_checkpoint_file(path):
    """Load a trusted local checkpoint across PyTorch weights_only defaults."""
    # Resume files contain Python and NumPy RNG objects and are trusted local files.
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # PyTorch versions predating the weights_only argument.
        return torch.load(path, map_location="cpu")


def load_model_weights(path, model, fold=None, role="model"):
    """Load model weights only, deliberately ignoring all training state."""
    checkpoint = load_checkpoint_file(path)
    state_dict = checkpoint.get("state_dict", checkpoint.get("model_state_dict"))
    if state_dict is None:
        raise ValueError(f"{role} checkpoint '{path}' contains no model state dictionary")
    normalized = OrderedDict()
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        if key.startswith("backbone."):
            key = key[len("backbone.") :]
        normalized[key] = value
    if getattr(model, "allows_missing_compensation_weights", False):
        incompatible = model.load_state_dict(normalized, strict=False)
        prefixes = getattr(model, "compensation_state_prefixes", ("feature_compensation.",))
        expected_missing = {name for name in model.state_dict() if name.startswith(prefixes)}
        actual_missing = set(incompatible.missing_keys)
        if actual_missing not in (set(), expected_missing) or incompatible.unexpected_keys:
            raise RuntimeError(
                "Compensated-model base checkpoint mismatch: missing={} unexpected={}".format(
                    incompatible.missing_keys, incompatible.unexpected_keys
                )
            )
        if actual_missing and (
            prefixes == ("presence_head.",)
            or getattr(model, "report_initialized_checkpoint_parameters", False)
        ):
            print("Verified newly initialized checkpoint parameters:")
            for name in sorted(actual_missing):
                print(" ", name)
    else:
        model.load_state_dict(normalized, strict=True)

    saved_fold = checkpoint.get("fold")
    if saved_fold is None:
        saved_fold = checkpoint.get("training_args", {}).get("fold")
    path_folds = [int(value) for value in re.findall(r"(?:^|[/\\])fold[_-](\d+)(?:[/\\]|$)", path)]
    inferred_fold = path_folds[-1] if path_folds else None
    if fold is not None and saved_fold is not None and int(saved_fold) != int(fold):
        raise ValueError(f"{role} checkpoint fold mismatch: checkpoint={saved_fold}, requested={fold}")
    if fold is not None and inferred_fold is not None and inferred_fold != int(fold):
        raise ValueError(f"{role} checkpoint path indicates fold {inferred_fold}, requested fold {fold}")
    if fold is not None and saved_fold is None and inferred_fold is None:
        warnings.warn(f"Could not verify fold identity for {role} checkpoint '{path}'")
    print(f"Loaded {role} weights only:")
    print("  path:", path)
    print("  checkpoint epoch:", checkpoint.get("epoch", "unknown"))
    print("  checkpoint best metric:", checkpoint.get("best_acc", checkpoint.get("best_metric", "unknown")))
    return checkpoint


def load_reconstruction_branch_weights(path, model, fold=None):
    """Load only the T1c reconstruction decoder from a compatible checkpoint."""
    checkpoint = load_checkpoint_file(path)
    state_dict = checkpoint.get("state_dict", checkpoint.get("model_state_dict"))
    if state_dict is None:
        raise ValueError(f"Reconstruction checkpoint '{path}' contains no model state dictionary")
    normalized = OrderedDict()
    for key, value in state_dict.items():
        key = key.removeprefix("module.").removeprefix("backbone.")
        if key.startswith(("t1c_decoder", "t1c_out_")):
            normalized[key] = value
    expected = {
        key: value
        for key, value in model.state_dict().items()
        if key.startswith(("t1c_decoder", "t1c_out_"))
    }
    missing = sorted(set(expected) - set(normalized))
    unexpected = sorted(set(normalized) - set(expected))
    mismatched = sorted(
        key
        for key in set(expected) & set(normalized)
        if expected[key].shape != normalized[key].shape
    )
    if missing or unexpected or mismatched:
        raise RuntimeError(
            "Reconstruction checkpoint mismatch: missing={} unexpected={} shape_mismatch={}".format(
                missing, unexpected, mismatched
            )
        )
    merged = model.state_dict()
    merged.update(normalized)
    model.load_state_dict(merged, strict=True)
    saved_fold = checkpoint.get("fold", checkpoint.get("training_args", {}).get("fold"))
    if fold is not None and saved_fold is not None and int(saved_fold) != int(fold):
        raise ValueError(
            f"Reconstruction checkpoint fold mismatch: checkpoint={saved_fold}, requested={fold}"
        )
    parameter_count = sum(value.numel() for value in normalized.values())
    print("Loaded T1c reconstruction branch weights only:")
    print("  path:", path)
    print("  checkpoint epoch:", checkpoint.get("epoch", "unknown"))
    print("  checkpoint best metric:", checkpoint.get("best_acc", checkpoint.get("best_metric", "unknown")))
    print("  loaded reconstruction parameters:", parameter_count)
    return checkpoint


def _validate_resume_identity(checkpoint, args):
    checks = (("fold", getattr(args, "fold", None)), ("experiment", getattr(args, "experiment_name", None)))
    for field, requested in checks:
        saved = checkpoint.get(field)
        if saved is not None and requested is not None and saved != requested:
            raise ValueError(
                "Resume checkpoint {} mismatch: checkpoint={!r}, requested={!r}".format(field, saved, requested)
            )


def _restore_rng_state(checkpoint):
    restorers = (
        ("python_rng_state", random.setstate),
        ("numpy_rng_state", np.random.set_state),
        ("torch_rng_state", torch.set_rng_state),
    )
    for key, restore in restorers:
        state = checkpoint.get(key)
        if state is None:
            warnings.warn("Resume checkpoint has no {}; exact RNG continuation is unavailable".format(key))
        else:
            restore(state)

    cuda_state = checkpoint.get("cuda_rng_state")
    if torch.cuda.is_available():
        if cuda_state is None:
            warnings.warn("Resume checkpoint has no cuda_rng_state; exact CUDA RNG continuation is unavailable")
        else:
            try:
                torch.cuda.set_rng_state_all(cuda_state)
            except (RuntimeError, ValueError, IndexError) as error:
                warnings.warn("Could not restore all CUDA RNG states: {}".format(error))


def load_training_checkpoint(path, model, optimizer, scheduler, scaler, args):
    """Restore a complete training state and return loop/best-metric metadata."""
    checkpoint = load_checkpoint_file(path)
    required = {
        "epoch",
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "scaler_state_dict",
        "best_metric",
        "best_epoch",
    }
    missing = sorted(required - set(checkpoint))
    if missing:
        raise ValueError("Resume checkpoint is missing required field(s): {}".format(", ".join(missing)))

    _validate_resume_identity(checkpoint, args)
    saved_amp = checkpoint.get("amp_enabled")
    if saved_amp is not None and bool(saved_amp) != bool(args.amp):
        raise ValueError(
            "Resume checkpoint AMP setting mismatch: checkpoint={}, requested={}".format(saved_amp, args.amp)
        )

    checkpoint_model = model.module if args.distributed else model
    checkpoint_model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    scheduler_state = checkpoint["scheduler_state_dict"]
    if (scheduler is None) != (scheduler_state is None):
        raise ValueError("Resume checkpoint scheduler does not match the requested LR schedule")
    if scheduler is not None:
        scheduler.load_state_dict(scheduler_state)

    scaler_state = checkpoint["scaler_state_dict"]
    if (scaler is None) != (scaler_state is None):
        raise ValueError("Resume checkpoint GradScaler state does not match the requested AMP setting")
    if scaler is not None:
        scaler.load_state_dict(scaler_state)

    _restore_rng_state(checkpoint)
    completed_epoch = int(checkpoint["epoch"])
    next_epoch = completed_epoch + 1
    current_lr = [group["lr"] for group in optimizer.param_groups]
    print("Resuming training from checkpoint:")
    print("  path:", path)
    print("  completed epoch:", completed_epoch)
    print("  next epoch:", next_epoch)
    print("  best metric:", checkpoint["best_metric"])
    print("  best epoch:", checkpoint["best_epoch"])
    print("  current LR:", current_lr)
    return {
        "start_epoch": next_epoch,
        "best_metric": float(checkpoint["best_metric"]),
        "best_epoch": int(checkpoint["best_epoch"]),
    }
