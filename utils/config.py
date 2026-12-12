"""YAML configuration helpers for the training entry point."""

import math
import os

import yaml


EXPECTED_CHANNEL_ORDER = ["t1n", "t1c", "t2w", "t2f"]
SPECIALIST_CHANNEL_ORDER = ["t1n", "t2w", "t2f"]
T1C_MISSING_SPECIALIST = "t1c_missing_3ch_specialist"
SCRATCH_SPECIALIST_MODALITIES = {
    "t1n": ["t1c", "t2w", "t2f"],
    "t1c": SPECIALIST_CHANNEL_ORDER,
    "t2w": ["t1n", "t1c", "t2f"],
    "t2f": ["t1n", "t1c", "t2w"],
}
T1C_SPECIALIST_ETTC_SAMPLING = "t1c_specialist_ettc_sampling"
T1C_SPECIALIST_ETTC_SAMPLING_PRESENCE = "t1c_specialist_ettc_sampling_presence"
T1C_SPECIALIST_RECON_REFINE = "not1c_specialist_multiscale_recon_refine"
T1C_SPECIALIST_RECON_ONLY = "not1c_specialist_multiscale_recon_only"
T1C_SPECIALIST_REFINE_ONLY = "not1c_specialist_refine_only"
T1C_SPECIALIST_RECON_ONLY_FROZEN = "not1c_specialist_multiscale_recon_only_frozen"
T1C_SPECIALIST_REFINE_ONLY_FROZEN = "not1c_specialist_refine_only_frozen"
T1C_SPECIALIST_RECON_GUIDED_REFINE = "not1c_specialist_frozen_recon_guided_refine"
T1C_SPECIALIST_LATENT_FUSION = "not1c_specialist_multiscale_latent_t1c_fusion"
T1C_SPECIALIST_HIERARCHICAL = "not1c_specialist_hierarchical_t1c_completion"
T1C_SPECIALIST_HIERARCHICAL_CALIBRATED = (
    "not1c_specialist_hierarchical_t1c_completion_calibrated"
)
C4_EXPERIMENT = "c4_proto_supcon_hardmining"
C4_CROP_EXPERIMENT = "c4_tumor_aware_crops"
C4_CROP_CONTROL = "c4_tumor_aware_crops_seg_only"
C4_CROP_BALANCED = "c4_tumor_aware_crops_balanced"
C4_CORRECTED = "c4_tumor_aware_crops_balanced_corrected"
C4_CORRECTED_CONTROL = "c4_tumor_aware_crops_seg_only_corrected"
C4_MATCHED_CORRECTED_EXPERIMENTS = (C4_CORRECTED, C4_CORRECTED_CONTROL)
C4_REVISED_CROP_EXPERIMENTS = (
    C4_CROP_EXPERIMENT, C4_CROP_CONTROL, C4_CROP_BALANCED, *C4_MATCHED_CORRECTED_EXPERIMENTS,
)
CROP_TISSUES = ("et", "non_enhancing_core", "edema", "background")
SPECIALIST_EXPERIMENTS = {
    T1C_MISSING_SPECIALIST,
    "t1n_missing_3ch_specialist",
    "t2w_missing_3ch_specialist",
    "t2f_missing_3ch_specialist",
    T1C_SPECIALIST_ETTC_SAMPLING,
    T1C_SPECIALIST_ETTC_SAMPLING_PRESENCE,
    T1C_SPECIALIST_RECON_REFINE,
    T1C_SPECIALIST_RECON_ONLY,
    T1C_SPECIALIST_REFINE_ONLY,
    T1C_SPECIALIST_RECON_ONLY_FROZEN,
    T1C_SPECIALIST_REFINE_ONLY_FROZEN,
    T1C_SPECIALIST_RECON_GUIDED_REFINE,
    T1C_SPECIALIST_LATENT_FUSION,
    T1C_SPECIALIST_HIERARCHICAL,
    T1C_SPECIALIST_HIERARCHICAL_CALIBRATED,
    C4_EXPERIMENT,
    C4_CROP_EXPERIMENT,
    C4_CROP_CONTROL,
    C4_CROP_BALANCED,
    C4_CORRECTED,
    C4_CORRECTED_CONTROL,
}
SPECIALIST_EPOCH_279_CHECKPOINT = "./runs/t1c_missing_3ch_specialist/fold_2/best_et_tc.pt"
EXPECTED_B1_MASKS = {
    "all": [1, 1, 1, 1],
    "no_t1n": [0, 1, 1, 1],
    "no_t1c": [1, 0, 1, 1],
    "no_t2w": [1, 1, 0, 1],
    "no_t2f": [1, 1, 1, 0],
}


_SECTION_ARGUMENTS = {
    "experiment": {"fold": "fold", "name": "experiment_name", "seed": "seed"},
    "data": {"dataset": "dataset", "data_dir": "data_dir", "json_list": "json_list"},
    "output": {"logdir": "logdir"},
    "training": {
        "max_epochs": "max_epochs",
        "batch_size": "batch_size",
        "workers": "workers",
        "optim_lr": "optim_lr",
        "optim_name": "optim_name",
        "reg_weight": "reg_weight",
        "momentum": "momentum",
        "noamp": "noamp",
        "lrschedule": "lrschedule",
        "warmup_epochs": "warmup_epochs",
        "squared_dice": "squared_dice",
    },
    "model": {
        "architecture": "architecture",
        "feature_size": "feature_size",
        "in_channels": "in_channels",
        "out_channels": "out_channels",
        "roi_x": "roi_x",
        "roi_y": "roi_y",
        "roi_z": "roi_z",
        "use_checkpoint": "use_checkpoint",
        "dropout_rate": "dropout_rate",
        "dropout_path_rate": "dropout_path_rate",
    },
    "validation": {
        "val_every": "val_every",
        "sw_batch_size": "sw_batch_size",
        "infer_overlap": "infer_overlap",
    },
    "checkpoint": {
        "save_checkpoint": "save_checkpoint",
        "save_best_all": "save_best_all",
        "save_best_no_t1c": "save_best_no_t1c",
        "save_last": "save_last",
    },
}

_FINETUNE_KEYS = {
    "enabled",
    "checkpoint",
    "restore_optimizer",
    "restore_scheduler",
    "restore_epoch",
    "train_all_parameters",
    "freeze_backbone",
    "freeze_decoder",
    "freeze_head",
    "required_epoch",
}
_KD_KEYS = {"enabled", "teacher_checkpoint", "apply_only_when_missing", "lambda_kd", "region_weights"}
_FEATURE_KD_KEYS = {
    "enabled",
    "teacher_checkpoint",
    "apply_only_when_missing",
    "lambda_feat",
    "loss",
    "feature_level",
}
_OUTPUT_KD_KEYS = {"enabled"}
_FEATURE_COMPENSATION_KEYS = {
    "enabled",
    "teacher_checkpoint",
    "apply_only_when_missing",
    "feature_level",
    "lambda_delta",
    "delta_loss",
    "zero_init_output",
}
_MULTI_SCALE_COMPENSATION_KEYS = {
    "enabled",
    "teacher_checkpoint",
    "apply_only_when_missing",
    "scales",
    "lambda_delta",
    "delta_loss",
    "zero_init_output",
}
_CROSS_SCALE_COMPENSATION_KEYS = {
    "enabled",
    "mode",
    "teacher_checkpoint",
    "apply_only_when_missing",
    "hidden_channels",
    "levels",
    "residual_weights",
    "lambda_delta",
    "delta_loss",
    "train_only_compensator",
}
_B6_KEYS = {
    "enabled",
    "checkpoint",
    "correction_condition",
    "feature_level",
    "hidden_channels",
    "bce_weight",
    "delta_reg_weight",
}
_SPECIALIST_KEYS = {
    "enabled",
    "input_modalities",
    "excluded_modality",
    "initialize_from_scratch",
    "ettc_aware_sampling",
    "lesion_presence",
    "presence_loss_weight",
}
_CROP_SAMPLING_KEYS = {
    "enabled", "et_ratio", "tc_non_et_ratio", "background_ratio",
    "strategy", "probabilities", "fallback",
}
CROP_DIAGNOSTIC_DEFAULTS = {
    "enabled": False,
    "warn_empty_fraction": .10,
    "warn_low_tumor_fraction": .30,
    "warn_min_et_fraction": .10,
    "warn_min_core_fraction": .10,
    "warn_min_supcon_fraction": .50,
    "warn_center_deviation": .15,
    "low_tumor_wt_voxels": 100,
    "save_examples": True,
    "max_examples_per_category": 3,
    "plot_every_epochs": 1,
}


def _validate_crop_diagnostics(config):
    diagnostics = config.get("diagnostics", {})
    if not isinstance(diagnostics, dict) or set(diagnostics) - {"crop_sampling"}:
        raise ValueError("diagnostics must be a mapping with optional crop_sampling")
    crop = diagnostics.get("crop_sampling", {})
    if not isinstance(crop, dict) or set(crop) - set(CROP_DIAGNOSTIC_DEFAULTS):
        raise ValueError("Unknown or invalid diagnostics.crop_sampling settings")
    for key, value in crop.items():
        if key.startswith("warn_"):
            valid = type(value) in (float, int) and 0 <= value <= 1
        elif key in ("enabled", "save_examples"):
            valid = type(value) is bool
        else:
            valid = type(value) is int and value >= (1 if key == "plot_every_epochs" else 0)
        if not valid:
            raise ValueError(f"Invalid diagnostics.crop_sampling.{key}")
_T1C_RECON_REFINE_KEYS = {
    "enabled",
    "enable_t1c_reconstruction",
    "enable_refinement",
    "lambda_recon",
    "lambda_refine",
    "reconstruction_deep_supervision",
    "reconstruction_loss_weights",
    "init_specialist_checkpoint",
    "baseline_metrics",
    "freeze_pretrained_specialist",
    "use_reconstruction_features_for_refinement",
    "reconstruction_init_checkpoint",
}
_DEBUG_KEYS = {"debug_gradients", "debug_parameter_updates"}
_LATENT_T1C_KEYS = {
    "enabled", "freeze_pretrained_specialist", "scales", "lambda_latent",
    "latent_scale_weights", "latent_beta", "fusion", "specialist_checkpoint",
    "teacher_checkpoint", "baseline_metrics", "debug_latent_scales", "architecture",
    "mapper_configs", "lambda_region", "lambda_uncertainty", "uncertainty",
    "alpha_init", "t1c_teacher", "teacher", "lambda_mag", "beta_region",
}
_LATENT_MAPPER_KEYS = {
    "hidden_channels", "depth", "num_heads", "window_size", "mlp_ratio", "use_checkpoint"
}
_UNCERTAINTY_KEYS = {"logvar_min", "logvar_max"}
_T1C_TEACHER_KEYS = {"type", "initialization", "trainable_adapter", "adapter_lr"}
_RESIDUAL_TEACHER_KEYS = {
    "enabled", "type", "checkpoint", "full_condition", "missing_condition", "latent_target"
}
_SPECIALIST_UNFREEZE_KEYS = {"enabled", "start_epoch", "modules", "lr"}
_CONTRASTIVE_KEYS = {
    "enabled", "feature_level", "embedding_dim", "separate_projection_heads",
    "prototypes", "supcon", "mining", "loss", "diagnostics", "visualization",
}
_B5_SCALES = {
    "scale_24": {"enabled": True, "channels": 96, "weight": 0.40},
    "scale_48": {"enabled": True, "channels": 48, "weight": 0.26},
    "scale_96": {"enabled": True, "channels": 48, "weight": 1.00},
}
_ORACLE_MODES = {
    "no_comp",
    "learned_comp",
    "oracle_deep",
    "oracle_deep_skip3",
    "oracle_multiscale",
    "teacher_full_reference",
    *(f"oracle_progressive_{index}" for index in range(1, 7)),
    "oracle_only_deep",
    "oracle_only_decoder5_skip",
    "oracle_only_decoder4_skip",
    "oracle_only_decoder3_skip",
    "oracle_only_decoder2_skip",
    "oracle_only_decoder1_skip",
}
_ORACLE_FEATURE_LEVELS = [
    "deep",
    "decoder5_skip",
    "decoder4_skip",
    "decoder3_skip",
    "decoder2_skip",
    "decoder1_skip",
]
_ORACLE_KEYS = {
    "enabled",
    "modes",
    "missing_modality",
    "missing_modalities",
    "t1c_channel_index",
    "student_checkpoint",
    "teacher_checkpoint",
    "learned_comp_reference",
    "learned_comp_tolerance",
    "diagnostics",
    "localization",
}
_B1_WEIGHTED_PROBABILITIES = {
    "all": 0.50,
    "no_t1n": 0.08,
    "no_t1c": 0.17,
    "no_t2w": 0.08,
    "no_t2f": 0.17,
}
_T1C_FOCUSED_EXPERIMENT = "b1_t1c_focused_50_50"
_T1C_FOCUSED_MASKS = {
    "all": EXPECTED_B1_MASKS["all"],
    "no_t1c": EXPECTED_B1_MASKS["no_t1c"],
}


def _validate_mask(name, values, field):
    if not isinstance(values, list) or len(values) != 4:
        raise ValueError(f"{field} '{name}' must contain exactly 4 entries")
    if any(type(value) is not int or value not in (0, 1) for value in values):
        raise ValueError(f"{field} '{name}' values must be integers equal to 0 or 1")
    if not any(values):
        raise ValueError(f"{field} '{name}' must keep at least one modality")


def validate_experiment_config(config):
    """Validate B0/B1-specific settings once, before any training starts."""
    if not isinstance(config, dict):
        raise ValueError("YAML configuration must be a mapping")

    sampling = config.get("sampling", {})
    if not isinstance(sampling, dict):
        raise ValueError("sampling must be a mapping")
    unknown = set(sampling) - {"strategy", "pos", "neg"}
    if unknown:
        raise ValueError(f"Unknown key(s) in sampling: {', '.join(sorted(unknown))}")
    if sampling:
        if sampling.get("strategy") != "tumor_aware":
            raise ValueError("sampling.strategy must be 'tumor_aware'")
        for key in ("pos", "neg"):
            value = sampling.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise ValueError(f"sampling.{key} must be a positive number")

    eval_only = config.get("eval_only", False)
    if not isinstance(eval_only, bool):
        raise ValueError("eval_only must be true or false")
    oracle = config.get("oracle_evaluation", {})
    if not isinstance(oracle, dict):
        raise ValueError("oracle_evaluation must be a mapping")
    unknown = set(oracle) - _ORACLE_KEYS
    if unknown:
        raise ValueError(f"Unknown key(s) in oracle_evaluation: {', '.join(sorted(unknown))}")
    oracle_enabled = oracle.get("enabled", False)
    if not isinstance(oracle_enabled, bool):
        raise ValueError("oracle_evaluation.enabled must be true or false")
    if oracle_enabled:
        if not eval_only:
            raise ValueError("Oracle evaluation is an evaluation-only diagnostic; set eval_only: true")
        modes = oracle.get("modes")
        if not isinstance(modes, list) or not modes or len(modes) != len(set(modes)):
            raise ValueError("oracle_evaluation.modes must be a non-empty list of unique modes")
        unsupported = set(modes) - _ORACLE_MODES
        if unsupported:
            raise ValueError(f"Unsupported oracle mode(s): {', '.join(sorted(unsupported))}")
        missing_modalities = oracle.get("missing_modalities")
        if missing_modalities is not None:
            valid_modalities = {"t1n", "t1c", "t2w", "t2f"}
            if (
                not isinstance(missing_modalities, list)
                or not missing_modalities
                or len(missing_modalities) != len(set(missing_modalities))
                or not set(missing_modalities).issubset(valid_modalities)
            ):
                raise ValueError(
                    "oracle_evaluation.missing_modalities must be a non-empty unique list "
                    "containing only t1n, t1c, t2w, and t2f"
                )
        else:
            if oracle.get("missing_modality", "t1c") != "t1c":
                raise ValueError(
                    "Use oracle_evaluation.missing_modalities for non-T1c localization"
                )
            if oracle.get("t1c_channel_index", 1) != 1:
                raise ValueError("Oracle evaluation requires t1c_channel_index: 1")
        if not oracle.get("student_checkpoint"):
            raise ValueError("oracle_evaluation.student_checkpoint is required")
        localization = oracle.get("localization", {})
        if not isinstance(localization, dict):
            raise ValueError("oracle_evaluation.localization must be a mapping")
        unknown_localization = set(localization) - {
            "enabled", "progressive", "per_scale", "progressive_levels", "per_scale_levels"
        }
        if unknown_localization:
            raise ValueError(
                "Unknown oracle localization key(s): "
                + ", ".join(sorted(unknown_localization))
            )
        for key in ("enabled", "progressive", "per_scale"):
            if key in localization and not isinstance(localization[key], bool):
                raise ValueError(f"oracle_evaluation.localization.{key} must be true or false")
        localization_enabled = localization.get("enabled", False)
        if localization_enabled and not (
            localization.get("progressive", False) or localization.get("per_scale", False)
        ):
            raise ValueError("Enabled oracle localization requires progressive or per_scale")
        for key in ("progressive_levels", "per_scale_levels"):
            if key in localization and localization[key] != _ORACLE_FEATURE_LEVELS:
                raise ValueError(
                    f"oracle_evaluation.localization.{key} must preserve the verified feature hierarchy"
                )
        teacher_modes = set(_ORACLE_MODES) - {"no_comp", "learned_comp"}
        if (teacher_modes.intersection(modes) or localization_enabled) and not oracle.get("teacher_checkpoint"):
            raise ValueError("oracle_evaluation.teacher_checkpoint is required by the selected modes")
        substitution_modes = teacher_modes - {"teacher_full_reference"}
        reference_mode = "no_comp" if missing_modalities else "learned_comp"
        if (substitution_modes.intersection(modes) or localization_enabled) and reference_mode not in modes:
            raise ValueError(
                f"Oracle substitution modes require {reference_mode} as the validation reference"
            )
        diagnostics = oracle.get("diagnostics", {})
        if not isinstance(diagnostics, dict):
            raise ValueError("oracle_evaluation.diagnostics must be a mapping")
        unknown_diagnostics = set(diagnostics) - {
            "print_feature_shapes", "verify_inputs", "verify_oracle_identity"
        }
        if unknown_diagnostics:
            raise ValueError(
                "Unknown oracle diagnostics key(s): " + ", ".join(sorted(unknown_diagnostics))
            )
        if any(not isinstance(value, bool) for value in diagnostics.values()):
            raise ValueError("oracle_evaluation diagnostics values must be true or false")
        reference = oracle.get("learned_comp_reference")
        if reference is not None:
            if not isinstance(reference, dict) or set(reference) != {"ET", "TC", "WT", "mean"}:
                raise ValueError("learned_comp_reference must contain exactly ET, TC, WT, and mean")
            if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in reference.values()):
                raise ValueError("learned_comp_reference values must be numbers")
        tolerance = oracle.get("learned_comp_tolerance", 0.005)
        if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or tolerance < 0:
            raise ValueError("learned_comp_tolerance must be a non-negative number")

    experiment = config.get("experiment", {})
    experiment_name = experiment.get("name")
    t1c_focused = experiment_name == _T1C_FOCUSED_EXPERIMENT
    specialist_finetune = experiment_name in {
        T1C_SPECIALIST_ETTC_SAMPLING,
        T1C_SPECIALIST_ETTC_SAMPLING_PRESENCE,
        C4_EXPERIMENT,
        *C4_REVISED_CROP_EXPERIMENTS,
    }
    c4_experiment = experiment_name in (C4_EXPERIMENT, C4_CROP_EXPERIMENT, C4_CROP_BALANCED, C4_CORRECTED)
    revised_crop_experiment = experiment_name in C4_REVISED_CROP_EXPERIMENTS
    _validate_crop_diagnostics(config)
    recon_refine_experiment = experiment_name in {
        T1C_SPECIALIST_RECON_REFINE,
        T1C_SPECIALIST_RECON_ONLY,
        T1C_SPECIALIST_REFINE_ONLY,
        T1C_SPECIALIST_RECON_ONLY_FROZEN,
        T1C_SPECIALIST_REFINE_ONLY_FROZEN,
        T1C_SPECIALIST_RECON_GUIDED_REFINE,
    }
    latent_experiment = experiment_name in {
        T1C_SPECIALIST_LATENT_FUSION,
        T1C_SPECIALIST_HIERARCHICAL,
        T1C_SPECIALIST_HIERARCHICAL_CALIBRATED,
    }
    hierarchical_experiment = experiment_name in {
        T1C_SPECIALIST_HIERARCHICAL,
        T1C_SPECIALIST_HIERARCHICAL_CALIBRATED,
    }
    calibrated_hierarchical = (
        experiment_name == T1C_SPECIALIST_HIERARCHICAL_CALIBRATED
    )
    warm_start_specialist = specialist_finetune or recon_refine_experiment or latent_experiment
    contrastive = config.get("contrastive", {})
    if not isinstance(contrastive, dict):
        raise ValueError("contrastive must be a mapping")
    unknown = set(contrastive) - _CONTRASTIVE_KEYS - {"image_support"}
    if unknown:
        raise ValueError(f"Unknown key(s) in contrastive: {', '.join(sorted(unknown))}")
    c4_enabled = contrastive.get("enabled", False)
    if not isinstance(c4_enabled, bool) or c4_enabled != c4_experiment:
        raise ValueError("contrastive.enabled must be true exactly for the C4 experiment")
    if c4_enabled:
        corrected = experiment_name == C4_CORRECTED
        if contrastive.get("image_support") != ("pre_intensity_bbox" if corrected else None):
            raise ValueError("pre_intensity_bbox image support is required for corrected balanced C4 only")
        if str(contrastive.get("feature_level")) != "48":
            raise ValueError("contrastive.feature_level must be '48'")
        if contrastive.get("separate_projection_heads") is not True:
            raise ValueError("C4 requires separate projection heads")
        if isinstance(contrastive.get("embedding_dim"), bool) or not isinstance(contrastive.get("embedding_dim"), int) or contrastive["embedding_dim"] < 1:
            raise ValueError("contrastive.embedding_dim must be a positive integer")
        required_nested = {
            "prototypes": {"enabled", "classes", "prototypes_per_class", "normalize", "occupancy_regularization", "temperature"},
            "supcon": {"enabled", "temperature", "prototype_aware_positives", "class_balanced_anchors"},
            "mining": {"enabled", "samples_per_crop", "random_fraction", "hard_fraction",
                       "exclude_ambiguous_boundaries", "et_core_hard_fraction"},
            "loss": {"prototype_weight", "supcon_weight", "diversity_weight", "auxiliary_warmup_epochs"},
            "diagnostics": {"gradient_interval", "gradient_cosine"},
            "visualization": {"interval", "max_embeddings", "fixed_seed"},
        }
        for section, allowed in required_nested.items():
            values = contrastive.get(section, {})
            if not isinstance(values, dict):
                raise ValueError(f"contrastive.{section} must be a mapping")
            extra = set(values) - allowed
            if extra:
                raise ValueError(f"Unknown key(s) in contrastive.{section}: {', '.join(sorted(extra))}")
        prototypes = contrastive.get("prototypes", {})
        if prototypes.get("enabled") is not True or prototypes.get("normalize") is not True:
            raise ValueError("C4 prototypes must be enabled and normalized")
        occupancy = prototypes.get("occupancy_regularization", False)
        if type(occupancy) is not bool or corrected and occupancy:
            raise ValueError("Set occupancy_regularization: false; C4 has no occupancy penalty")
        if prototypes.get("classes") != 4 or isinstance(prototypes.get("prototypes_per_class"), bool) or not isinstance(prototypes.get("prototypes_per_class"), int) or prototypes.get("prototypes_per_class", 0) < 1:
            raise ValueError("C4 requires four classes and at least one prototype per class")
        supcon = contrastive.get("supcon", {})
        if supcon.get("enabled") is not True:
            raise ValueError("C4 SupCon must be enabled")
        for field, value in (("prototypes.temperature", prototypes.get("temperature")), ("supcon.temperature", supcon.get("temperature"))):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise ValueError(f"contrastive.{field} must be positive")
        mining = contrastive.get("mining", {})
        balanced = supcon.get("class_balanced_anchors", False)
        focus = mining.get("et_core_hard_fraction", 0.0)
        if type(balanced) is not bool or type(focus) not in (int, float) or not 0 <= focus <= 1:
            raise ValueError("Invalid SupCon class balancing or ET/core mining fraction")
        if experiment_name in (C4_CROP_BALANCED, C4_CORRECTED):
            if not balanced or focus <= 0:
                raise ValueError("The balanced experiment requires both class balancing and ET/core mining")
        elif balanced or focus:
            raise ValueError("Class balancing and ET/core mining require the separate balanced experiment")
        if mining.get("enabled") is not True or isinstance(mining.get("samples_per_crop"), bool) or not isinstance(mining.get("samples_per_crop"), int) or mining.get("samples_per_crop", 0) < 1:
            raise ValueError("C4 mining must be enabled with a positive samples_per_crop")
        if not math.isclose(float(mining.get("random_fraction", -1)) + float(mining.get("hard_fraction", -1)), 1.0, abs_tol=1e-8):
            raise ValueError("C4 mining fractions must sum to 1")
        if any(isinstance(mining.get(key), bool) or not isinstance(mining.get(key), (int, float)) or mining.get(key) < 0 for key in ("random_fraction", "hard_fraction")):
            raise ValueError("C4 mining fractions must be non-negative numbers")
        losses = contrastive.get("loss", {})
        for key in ("prototype_weight", "supcon_weight", "diversity_weight"):
            value = losses.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f"contrastive.loss.{key} must be non-negative")
        warmup = losses.get("auxiliary_warmup_epochs")
        if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
            raise ValueError("contrastive.loss.auxiliary_warmup_epochs must be a non-negative integer")
    latent_completion = config.get("latent_t1c_completion", {})
    if not isinstance(latent_completion, dict):
        raise ValueError("latent_t1c_completion must be a mapping")
    unknown = set(latent_completion) - _LATENT_T1C_KEYS
    if unknown:
        raise ValueError(f"Unknown key(s) in latent_t1c_completion: {', '.join(sorted(unknown))}")
    latent_enabled = latent_completion.get("enabled", False)
    if not isinstance(latent_enabled, bool) or latent_enabled != latent_experiment:
        raise ValueError("latent_t1c_completion.enabled must match the latent T1c experiment")
    if latent_enabled:
        if latent_completion.get("freeze_pretrained_specialist") is not True:
            raise ValueError("The initial latent T1c experiment must freeze the specialist")
        if latent_completion.get("scales") != ["24", "48", "96"]:
            raise ValueError("latent_t1c_completion.scales must be ['24', '48', '96']")
        value = latent_completion.get("lambda_latent")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ValueError("latent_t1c_completion.lambda_latent must be non-negative")
        weights = latent_completion.get("latent_scale_weights")
        if not isinstance(weights, dict) or set(weights) != {"24", "48", "96"}:
            raise ValueError("latent_scale_weights must contain 24, 48, and 96")
        if not math.isclose(sum(weights.values()), 1.0, rel_tol=0.0, abs_tol=1e-8):
            raise ValueError("latent_scale_weights must sum to 1.0")
        beta = latent_completion.get("latent_beta", 1.0)
        if isinstance(beta, bool) or not isinstance(beta, (int, float)) or beta < 0:
            raise ValueError("latent_beta must be non-negative")
        fusion = latent_completion.get("fusion")
        if calibrated_hierarchical:
            expected_fusion = {
                "type": "uncertainty_region_residual",
                "mode": "region_enhanced",
            }
        elif hierarchical_experiment:
            expected_fusion = {"type": "uncertainty_region_residual"}
        else:
            expected_fusion = {
                "type": "gated_residual",
                "spatial_attention": True,
                "channel_attention": True,
            }
        if fusion != expected_fusion:
            raise ValueError(f"latent fusion must be configured as {expected_fusion}")
        if not latent_completion.get("specialist_checkpoint"):
            raise ValueError("latent_t1c_completion.specialist_checkpoint is required")
        if not latent_completion.get("teacher_checkpoint") and not latent_completion.get("teacher"):
            raise ValueError("latent_t1c_completion requires teacher_checkpoint or teacher")
        baseline_metrics = latent_completion.get("baseline_metrics")
        if not isinstance(baseline_metrics, dict) or set(baseline_metrics) != {
            "ET", "TC", "WT", "ET_TC_mean"
        }:
            raise ValueError("latent baseline_metrics must contain ET, TC, WT, and ET_TC_mean")
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in baseline_metrics.values()
        ):
            raise ValueError("latent baseline_metrics values must be numeric")
        if not isinstance(latent_completion.get("debug_latent_scales", False), bool):
            raise ValueError("debug_latent_scales must be true or false")
        mapper_architecture = latent_completion.get("architecture", "residual_attention")
        if mapper_architecture not in {
            "residual_attention", "swin_windowed", "hierarchical_uncertainty_region"
        }:
            raise ValueError(
                "Unsupported latent_t1c_completion.architecture"
            )
        if hierarchical_experiment != (mapper_architecture == "hierarchical_uncertainty_region"):
            raise ValueError(
                "hierarchical experiment name must match hierarchical_uncertainty_region architecture"
            )
        mapper_configs = latent_completion.get("mapper_configs")
        if mapper_architecture == "residual_attention":
            if mapper_configs is not None:
                raise ValueError("residual_attention must not define mapper_configs")
        else:
            if not isinstance(mapper_configs, dict) or set(mapper_configs) != {"24", "48", "96"}:
                raise ValueError("swin_windowed mapper_configs must contain 24, 48, and 96")
            for scale, mapper in mapper_configs.items():
                if not isinstance(mapper, dict):
                    raise ValueError(f"mapper_configs.{scale} must be a mapping")
                unknown_mapper = set(mapper) - _LATENT_MAPPER_KEYS
                if unknown_mapper:
                    raise ValueError(
                        f"Unknown mapper_configs.{scale} key(s): "
                        + ", ".join(sorted(unknown_mapper))
                    )
                hidden = mapper.get("hidden_channels")
                depth = mapper.get("depth")
                heads = mapper.get("num_heads")
                window = mapper.get("window_size")
                ratio = mapper.get("mlp_ratio")
                checkpointing = mapper.get("use_checkpoint", True)
                if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in (hidden, depth, heads)):
                    raise ValueError(f"mapper_configs.{scale} widths/depth/heads must be positive integers")
                if hidden % heads:
                    raise ValueError(f"mapper_configs.{scale}.hidden_channels must divide evenly by num_heads")
                if (
                    not isinstance(window, list)
                    or len(window) != 3
                    or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in window)
                ):
                    raise ValueError(f"mapper_configs.{scale}.window_size must be three positive integers")
                if any(int(scale) % value for value in window):
                    raise ValueError(f"mapper_configs.{scale}.window_size must divide scale {scale}")
                if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or ratio <= 0:
                    raise ValueError(f"mapper_configs.{scale}.mlp_ratio must be positive")
                if not isinstance(checkpointing, bool):
                    raise ValueError(f"mapper_configs.{scale}.use_checkpoint must be true or false")
        if mapper_architecture == "hierarchical_uncertainty_region":
            for key in ("lambda_region", "lambda_uncertainty", "alpha_init"):
                value = latent_completion.get(key)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                    raise ValueError(f"latent_t1c_completion.{key} must be non-negative")
            uncertainty = latent_completion.get("uncertainty")
            if not isinstance(uncertainty, dict) or set(uncertainty) != _UNCERTAINTY_KEYS:
                raise ValueError("uncertainty must contain logvar_min and logvar_max")
            if not uncertainty["logvar_min"] < uncertainty["logvar_max"]:
                raise ValueError("uncertainty.logvar_min must be less than logvar_max")
            magnitude_weight = latent_completion.get("lambda_mag", 0.0)
            region_enhancement = latent_completion.get("beta_region", 1.0)
            for key, value in (
                ("lambda_mag", magnitude_weight),
                ("beta_region", region_enhancement),
            ):
                if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                    raise ValueError(f"latent_t1c_completion.{key} must be non-negative")
            if calibrated_hierarchical:
                if not math.isclose(float(magnitude_weight), 0.1):
                    raise ValueError("calibrated hierarchical experiment requires lambda_mag: 0.1")
                if not math.isclose(float(region_enhancement), 1.0):
                    raise ValueError("calibrated hierarchical experiment requires beta_region: 1.0")
                if not math.isclose(float(latent_completion["alpha_init"]), 0.05):
                    raise ValueError("calibrated hierarchical experiment requires alpha_init: 0.05")
            residual_teacher = latent_completion.get("teacher")
            if residual_teacher is not None:
                if not isinstance(residual_teacher, dict) or set(residual_teacher) != _RESIDUAL_TEACHER_KEYS:
                    raise ValueError("teacher configuration is incomplete")
                expected_teacher = {
                    "enabled": True,
                    "type": "b1_t1c_contribution",
                    "checkpoint": "./runs/b1_modality_dropout_weighted/fold_2/model.pt",
                    "full_condition": {"modalities": ["t1n", "t1c", "t2w", "t2f"]},
                    "missing_condition": {"missing_modality": "t1c"},
                    "latent_target": {"type": "feature_difference"},
                }
                if residual_teacher != expected_teacher:
                    raise ValueError("hierarchical B1 residual teacher configuration does not match Fold-2 B1")
            else:
                teacher_config = latent_completion.get("t1c_teacher")
                if not isinstance(teacher_config, dict) or set(teacher_config) != _T1C_TEACHER_KEYS:
                    raise ValueError("t1c_teacher configuration is incomplete")
                if teacher_config["type"] != "b0_t1c_only_masked":
                    raise ValueError("t1c_teacher.type must be b0_t1c_only_masked")
                if teacher_config["initialization"] != "frozen_b0_checkpoint":
                    raise ValueError("t1c_teacher must initialize from the frozen B0 checkpoint")
                if teacher_config["trainable_adapter"] is not False:
                    raise ValueError("The B0 T1c-only teacher has no trainable adapter")
                if teacher_config["adapter_lr"] > 0.000005:
                    raise ValueError("t1c_teacher.adapter_lr must be <= 5e-6")
    specialist_unfreeze = config.get("specialist_unfreeze", {})
    if not isinstance(specialist_unfreeze, dict):
        raise ValueError("specialist_unfreeze must be a mapping")
    unknown = set(specialist_unfreeze) - _SPECIALIST_UNFREEZE_KEYS
    if unknown:
        raise ValueError(f"Unknown key(s) in specialist_unfreeze: {', '.join(sorted(unknown))}")
    if specialist_unfreeze.get("enabled", False):
        if not latent_enabled:
            raise ValueError("specialist_unfreeze is supported only by latent T1c completion")
        if specialist_unfreeze.get("modules") != ["late_decoder", "segmentation_head"]:
            raise ValueError("specialist_unfreeze.modules must be late_decoder, segmentation_head")
        if specialist_unfreeze.get("start_epoch", -1) < 0 or specialist_unfreeze.get("lr", 0) <= 0:
            raise ValueError("specialist_unfreeze requires non-negative start_epoch and positive lr")
    recon_refine = config.get("t1c_recon_refine", {})
    if not isinstance(recon_refine, dict):
        raise ValueError("t1c_recon_refine must be a mapping")
    unknown = set(recon_refine) - _T1C_RECON_REFINE_KEYS
    if unknown:
        raise ValueError(f"Unknown key(s) in t1c_recon_refine: {', '.join(sorted(unknown))}")
    recon_refine_enabled = recon_refine.get("enabled", False)
    if not isinstance(recon_refine_enabled, bool):
        raise ValueError("t1c_recon_refine.enabled must be true or false")
    if recon_refine_enabled != recon_refine_experiment:
        raise ValueError(
            "t1c_recon_refine.enabled must be used exactly with the reconstruction/refinement experiment"
        )
    if recon_refine_enabled:
        expected_branches = {
            T1C_SPECIALIST_RECON_REFINE: (True, True),
            T1C_SPECIALIST_RECON_ONLY: (True, False),
            T1C_SPECIALIST_REFINE_ONLY: (False, True),
            T1C_SPECIALIST_RECON_ONLY_FROZEN: (True, False),
            T1C_SPECIALIST_REFINE_ONLY_FROZEN: (False, True),
            T1C_SPECIALIST_RECON_GUIDED_REFINE: (True, True),
        }[experiment_name]
        actual_branches = (
            recon_refine.get("enable_t1c_reconstruction"),
            recon_refine.get("enable_refinement"),
        )
        if actual_branches != expected_branches:
            raise ValueError(
                "t1c_recon_refine branch flags must be reconstruction={} refinement={} for {}".format(
                    *expected_branches, experiment_name
                )
            )
        for key in ("lambda_recon", "lambda_refine"):
            value = recon_refine.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f"t1c_recon_refine.{key} must be a non-negative number")
        expected_lambdas = {
            T1C_SPECIALIST_RECON_REFINE: (0.1, 0.5),
            T1C_SPECIALIST_RECON_ONLY: (0.1, 0.0),
            T1C_SPECIALIST_REFINE_ONLY: (0.0, 0.5),
            T1C_SPECIALIST_RECON_ONLY_FROZEN: (0.1, 0.0),
            T1C_SPECIALIST_REFINE_ONLY_FROZEN: (0.0, 0.5),
            T1C_SPECIALIST_RECON_GUIDED_REFINE: (0.1, 1.0),
        }[experiment_name]
        if (
            float(recon_refine["lambda_recon"]),
            float(recon_refine["lambda_refine"]),
        ) != expected_lambdas:
            raise ValueError(
                "t1c_recon_refine lambdas must be lambda_recon={} lambda_refine={} for {}".format(
                    *expected_lambdas, experiment_name
                )
            )
        if not isinstance(recon_refine.get("reconstruction_deep_supervision"), bool):
            raise ValueError(
                "t1c_recon_refine.reconstruction_deep_supervision must be true or false"
            )
        weights = recon_refine.get("reconstruction_loss_weights")
        if recon_refine.get("enable_t1c_reconstruction"):
            if not isinstance(weights, dict) or set(weights) != {"low", "mid", "full"}:
                raise ValueError(
                    "t1c_recon_refine.reconstruction_loss_weights must contain low, mid, and full"
                )
            if any(
                isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0
                for value in weights.values()
            ) or not math.isclose(sum(weights.values()), 1.0, rel_tol=0.0, abs_tol=1e-8):
                raise ValueError("T1c reconstruction loss weights must be non-negative and sum to 1.0")
        baseline_metrics = recon_refine.get("baseline_metrics")
        if baseline_metrics is not None:
            if not isinstance(baseline_metrics, dict) or set(baseline_metrics) != {
                "ET", "TC", "WT", "ET_TC_mean"
            }:
                raise ValueError("t1c_recon_refine.baseline_metrics must contain ET, TC, WT, ET_TC_mean")
            if any(
                isinstance(value, bool) or not isinstance(value, (int, float))
                for value in baseline_metrics.values()
            ):
                raise ValueError("t1c_recon_refine.baseline_metrics values must be numeric")
        init_checkpoint = recon_refine.get("init_specialist_checkpoint")
        if init_checkpoint is not None and (
            not isinstance(init_checkpoint, str) or not init_checkpoint.strip()
        ):
            raise ValueError(
                "t1c_recon_refine.init_specialist_checkpoint must be a non-empty path or null"
            )
        freeze_specialist = recon_refine.get("freeze_pretrained_specialist", False)
        if not isinstance(freeze_specialist, bool):
            raise ValueError("t1c_recon_refine.freeze_pretrained_specialist must be true or false")
        frozen_experiment = experiment_name in {
            T1C_SPECIALIST_RECON_ONLY_FROZEN,
            T1C_SPECIALIST_REFINE_ONLY_FROZEN,
            T1C_SPECIALIST_RECON_GUIDED_REFINE,
        }
        if freeze_specialist != frozen_experiment:
            raise ValueError(
                "freeze_pretrained_specialist must be {} for {}".format(
                    str(frozen_experiment).lower(), experiment_name
                )
            )
        guided_refinement = recon_refine.get(
            "use_reconstruction_features_for_refinement", False
        )
        if not isinstance(guided_refinement, bool):
            raise ValueError(
                "use_reconstruction_features_for_refinement must be true or false"
            )
        expected_guided = experiment_name == T1C_SPECIALIST_RECON_GUIDED_REFINE
        if guided_refinement != expected_guided:
            raise ValueError(
                "use_reconstruction_features_for_refinement must be {} for {}".format(
                    str(expected_guided).lower(), experiment_name
                )
            )
        reconstruction_init = recon_refine.get("reconstruction_init_checkpoint")
        if reconstruction_init is not None and (
            not isinstance(reconstruction_init, str) or not reconstruction_init.strip()
        ):
            raise ValueError(
                "t1c_recon_refine.reconstruction_init_checkpoint must be a non-empty path or null"
            )
    debug = config.get("debug", {})
    if not isinstance(debug, dict):
        raise ValueError("debug must be a mapping")
    unknown = set(debug) - _DEBUG_KEYS
    if unknown:
        raise ValueError(f"Unknown key(s) in debug: {', '.join(sorted(unknown))}")
    if any(not isinstance(value, bool) for value in debug.values()):
        raise ValueError("debug values must be true or false")
    specialist = config.get("specialist", {})
    if not isinstance(specialist, dict):
        raise ValueError("specialist must be a mapping")
    unknown = set(specialist) - _SPECIALIST_KEYS
    if unknown:
        raise ValueError(f"Unknown key(s) in specialist: {', '.join(sorted(unknown))}")
    specialist_enabled = specialist.get("enabled", False)
    if not isinstance(specialist_enabled, bool):
        raise ValueError("specialist.enabled must be true or false")
    if specialist_enabled != (experiment_name in SPECIALIST_EXPERIMENTS):
        raise ValueError(
            "specialist.enabled must be used exactly with a 3-channel specialist experiment"
        )
    crop_sampling = config.get("crop_sampling", {})
    if not isinstance(crop_sampling, dict):
        raise ValueError("crop_sampling must be a mapping")
    unknown = set(crop_sampling) - _CROP_SAMPLING_KEYS
    if unknown:
        raise ValueError(f"Unknown key(s) in crop_sampling: {', '.join(sorted(unknown))}")
    crop_sampling_enabled = crop_sampling.get("enabled", False)
    if not isinstance(crop_sampling_enabled, bool):
        raise ValueError("crop_sampling.enabled must be true or false")
    crop_strategy = crop_sampling.get("strategy", "legacy")
    if crop_strategy not in ("legacy", "tumor_aware"):
        raise ValueError("crop_sampling.strategy must be legacy or tumor_aware")
    if crop_sampling_enabled and crop_strategy == "tumor_aware":
        if not revised_crop_experiment:
            raise ValueError("Four-category sampling requires a revised C4 experiment")
        probabilities = crop_sampling.get("probabilities")
        if (not isinstance(probabilities, dict) or set(probabilities) != set(CROP_TISSUES)
                or any(type(p) not in (int, float) or not 0 <= p <= 1 for p in probabilities.values())
                or not math.isclose(sum(probabilities.values()), 1, abs_tol=1e-8)):
            raise ValueError("crop_sampling.probabilities must specify all four tissues and sum to 1")
        fallback = crop_sampling.get("fallback", {})
        if not isinstance(fallback, dict) or set(fallback) - set(CROP_TISSUES[:-1]):
            raise ValueError("crop_sampling.fallback must map tumor categories to fallback lists")
        for tissue, order in fallback.items():
            if (not isinstance(order, list) or not order or order[-1] != "background"
                    or any(item not in CROP_TISSUES or item == tissue for item in order)
                    or len(order) != len(CROP_TISSUES) - 1
                    or set(order) != set(CROP_TISSUES) - {tissue}):
                raise ValueError(f"Invalid fallback for {tissue}; list both alternate tumor tissues then background")
    elif crop_sampling_enabled:
        ratios = []
        for key in ("et_ratio", "tc_non_et_ratio", "background_ratio"):
            value = crop_sampling.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f"crop_sampling.{key} must be a non-negative number")
            ratios.append(float(value))
        if not math.isclose(sum(ratios), 1.0, rel_tol=0.0, abs_tol=1e-8):
            raise ValueError("crop_sampling ratios must sum to 1.0")
    cross_compensation = config.get("cross_scale_compensation", {})
    if not isinstance(cross_compensation, dict):
        raise ValueError("cross_scale_compensation must be a mapping")
    unknown = set(cross_compensation) - _CROSS_SCALE_COMPENSATION_KEYS
    if unknown:
        raise ValueError(
            f"Unknown key(s) in cross_scale_compensation: {', '.join(sorted(unknown))}"
        )
    cross_enabled = cross_compensation.get("enabled", False)
    if not isinstance(cross_enabled, bool):
        raise ValueError("cross_scale_compensation.enabled must be true or false")

    b6 = config.get("b6", {})
    if not isinstance(b6, dict):
        raise ValueError("b6 must be a mapping")
    unknown = set(b6) - _B6_KEYS
    if unknown:
        raise ValueError(f"Unknown key(s) in b6: {', '.join(sorted(unknown))}")
    b6_enabled = b6.get("enabled", False)
    if not isinstance(b6_enabled, bool):
        raise ValueError("b6.enabled must be true or false")
    if b6_enabled:
        expected_b1 = "./runs/b1_modality_dropout_weighted/fold_2/model.pt"
        if b6.get("checkpoint") != expected_b1:
            raise ValueError(f"B6a must initialize from '{expected_b1}'")
        if b6.get("correction_condition") != "no_t1c":
            raise ValueError("b6.correction_condition must be 'no_t1c'")
        if b6.get("feature_level") != 96:
            raise ValueError("b6.feature_level must be 96")
        if b6.get("hidden_channels") != [32, 32, 16]:
            raise ValueError("b6.hidden_channels must be [32, 32, 16]")
        for key, default in (("bce_weight", 0.5), ("delta_reg_weight", 1e-4)):
            value = b6.get(key, default)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f"b6.{key} must be a non-negative number")

    missing = config.get("missing_modality", {})
    if not isinstance(missing, dict):
        raise ValueError("missing_modality must be a mapping")
    enabled = missing.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("missing_modality.enabled must be true or false")

    architecture = config.get("model", {}).get("architecture", "swinunetr")
    if architecture not in ("swinunetr", "swinunetr_b2", "swinunetr_b3"):
        raise ValueError(f"Unsupported model.architecture '{architecture}'")
    if architecture in ("swinunetr_b2", "swinunetr_b3"):
        in_channels = config.get("model", {}).get("in_channels", 4)
        feature_size = config.get("model", {}).get("feature_size", 48)
        if in_channels != 4:
            raise ValueError(f"{architecture} requires model.in_channels = 4")
        if feature_size % in_channels != 0:
            raise ValueError(f"{architecture} feature_size must be divisible by the number of modalities")
    if architecture == "swinunetr_b3":
        b3 = config.get("model", {}).get("b3")
        if not isinstance(b3, dict):
            raise ValueError("swinunetr_b3 requires model.b3 to be a mapping")
        unknown = set(b3) - {"num_experts", "fusion_mode", "gate_hidden_dim"}
        if unknown:
            raise ValueError(f"Unknown key(s) in model.b3: {', '.join(sorted(unknown))}")
        num_experts = b3.get("num_experts", 4)
        if isinstance(num_experts, bool) or not isinstance(num_experts, int) or num_experts < 1:
            raise ValueError("model.b3.num_experts must be a positive integer")
        fusion_mode = b3.get("fusion_mode", "learned")
        if fusion_mode not in ("uniform", "learned"):
            raise ValueError("model.b3.fusion_mode must be 'uniform' or 'learned'")
        gate_hidden_dim = b3.get("gate_hidden_dim", 16)
        if isinstance(gate_hidden_dim, bool) or not isinstance(gate_hidden_dim, int) or gate_hidden_dim < 1:
            raise ValueError("model.b3.gate_hidden_dim must be a positive integer")

    if enabled:
        if config.get("model", {}).get("in_channels", 4) != 4:
            raise ValueError("B1 requires model.in_channels = 4")
        expected_strategy = "weighted_mask_sampling" if t1c_focused else "random_single_drop"
        if missing.get("strategy") != expected_strategy:
            raise ValueError(
                f"missing_modality.strategy must be '{expected_strategy}' for this experiment"
            )
        channel_order = missing.get("channel_order")
        if channel_order != EXPECTED_CHANNEL_ORDER:
            raise ValueError(
                "missing_modality.channel_order must be exactly "
                f"{EXPECTED_CHANNEL_ORDER} (the BraTS JSON image order)"
            )
        masks = missing.get("training_masks")
        if not isinstance(masks, list) or not masks:
            raise ValueError("missing_modality.training_masks must be a non-empty list")
        names = []
        probabilities = []
        for index, mask in enumerate(masks):
            if not isinstance(mask, dict):
                raise ValueError(f"training mask at index {index} must be a mapping")
            name = mask.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError(f"training mask at index {index} needs a non-empty name")
            if "probability" not in mask:
                raise ValueError(f"training mask '{name}' is missing probability")
            probability = mask["probability"]
            if isinstance(probability, bool) or not isinstance(probability, (int, float)) or probability < 0:
                raise ValueError(f"training mask '{name}' probability must be a non-negative number")
            _validate_mask(name, mask.get("values"), "training mask")
            names.append(name)
            probabilities.append(float(probability))
        if len(names) != len(set(names)):
            raise ValueError("training mask names must be unique")
        configured_masks = {mask["name"]: mask["values"] for mask in masks}
        expected_training_masks = (
            _T1C_FOCUSED_MASKS
            if t1c_focused
            else ({"no_t1c": EXPECTED_B1_MASKS["no_t1c"]} if (cross_enabled or b6_enabled) else EXPECTED_B1_MASKS)
        )
        if configured_masks != expected_training_masks:
            raise ValueError(f"Training masks must be exactly {expected_training_masks}")
        if not math.isclose(sum(probabilities), 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(
                "training mask probabilities must sum to 1.0; "
                f"got {sum(probabilities):.12g}"
            )

    finetune = config.get("finetune", {})
    if not isinstance(finetune, dict):
        raise ValueError("finetune must be a mapping")
    unknown = set(finetune) - _FINETUNE_KEYS
    if unknown:
        raise ValueError(f"Unknown key(s) in finetune: {', '.join(sorted(unknown))}")
    finetune_enabled = finetune.get("enabled", False)
    if not isinstance(finetune_enabled, bool):
        raise ValueError("finetune.enabled must be true or false")
    if finetune_enabled and not finetune.get("checkpoint"):
        raise ValueError("finetune.checkpoint is required when fine-tuning is enabled")
    if t1c_focused:
        required_finetune = {
            "enabled": True,
            "restore_optimizer": False,
            "restore_scheduler": False,
            "restore_epoch": False,
            "train_all_parameters": True,
            "freeze_backbone": False,
            "freeze_decoder": False,
            "freeze_head": False,
        }
        for key, expected in required_finetune.items():
            if finetune.get(key) is not expected:
                raise ValueError(f"T1c-focused fine-tuning requires finetune.{key}: {str(expected).lower()}")
        expected_checkpoint = "./runs/b1_modality_dropout_weighted/fold_2/model.pt"
        if finetune.get("checkpoint") != expected_checkpoint:
            raise ValueError(
                f"T1c-focused fine-tuning must initialize from '{expected_checkpoint}'"
            )

    kd = config.get("knowledge_distillation", {})
    if not isinstance(kd, dict):
        raise ValueError("knowledge_distillation must be a mapping")
    unknown = set(kd) - _KD_KEYS
    if unknown:
        raise ValueError(f"Unknown key(s) in knowledge_distillation: {', '.join(sorted(unknown))}")
    kd_enabled = kd.get("enabled", False)
    if not isinstance(kd_enabled, bool):
        raise ValueError("knowledge_distillation.enabled must be true or false")
    if kd_enabled:
        if not finetune_enabled:
            raise ValueError("knowledge distillation requires finetune.enabled = true")
        if architecture != "swinunetr":
            raise ValueError("B4 output distillation requires model.architecture = 'swinunetr'")
        if not kd.get("teacher_checkpoint"):
            raise ValueError("knowledge_distillation.teacher_checkpoint is required")
        if kd.get("apply_only_when_missing", "t1c") != "t1c":
            raise ValueError("B4a knowledge distillation must apply only when t1c is missing")
        lambda_kd = kd.get("lambda_kd", 0.5)
        if isinstance(lambda_kd, bool) or not isinstance(lambda_kd, (int, float)) or lambda_kd < 0:
            raise ValueError("knowledge_distillation.lambda_kd must be a non-negative number")
        weights = kd.get("region_weights", {"et": 1.0, "tc": 1.0, "wt": 0.25})
        if not isinstance(weights, dict) or set(weights) != {"et", "tc", "wt"}:
            raise ValueError("knowledge_distillation.region_weights must contain exactly et, tc, and wt")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0 for value in weights.values()):
            raise ValueError("knowledge_distillation region weights must be non-negative numbers")

    feature_kd = config.get("feature_kd", {})
    if not isinstance(feature_kd, dict):
        raise ValueError("feature_kd must be a mapping")
    unknown = set(feature_kd) - _FEATURE_KD_KEYS
    if unknown:
        raise ValueError(f"Unknown key(s) in feature_kd: {', '.join(sorted(unknown))}")
    feature_kd_enabled = feature_kd.get("enabled", False)
    if not isinstance(feature_kd_enabled, bool):
        raise ValueError("feature_kd.enabled must be true or false")

    output_kd = config.get("output_kd", {})
    if not isinstance(output_kd, dict):
        raise ValueError("output_kd must be a mapping")
    unknown = set(output_kd) - _OUTPUT_KD_KEYS
    if unknown:
        raise ValueError(f"Unknown key(s) in output_kd: {', '.join(sorted(unknown))}")
    output_kd_enabled = output_kd.get("enabled", kd_enabled)
    if not isinstance(output_kd_enabled, bool):
        raise ValueError("output_kd.enabled must be true or false")
    if output_kd_enabled != kd_enabled:
        raise ValueError(
            "output_kd.enabled must match knowledge_distillation.enabled; "
            "knowledge_distillation remains the backward-compatible B4a configuration"
        )

    feature_compensation = config.get("feature_compensation", {})
    if not isinstance(feature_compensation, dict):
        raise ValueError("feature_compensation must be a mapping")
    unknown = set(feature_compensation) - _FEATURE_COMPENSATION_KEYS
    if unknown:
        raise ValueError(
            f"Unknown key(s) in feature_compensation: {', '.join(sorted(unknown))}"
        )
    compensation_enabled = feature_compensation.get("enabled", False)
    if not isinstance(compensation_enabled, bool):
        raise ValueError("feature_compensation.enabled must be true or false")
    if compensation_enabled:
        if not finetune_enabled:
            raise ValueError("feature compensation requires finetune.enabled = true")
        if architecture != "swinunetr":
            raise ValueError("B4c feature compensation requires model.architecture = 'swinunetr'")
        if kd_enabled or output_kd_enabled or feature_kd_enabled:
            raise ValueError("B4c must not enable output/logit KD or B4b feature KD")
        if not feature_compensation.get("teacher_checkpoint"):
            raise ValueError("feature_compensation.teacher_checkpoint is required")
        if feature_compensation.get("apply_only_when_missing", "t1c") != "t1c":
            raise ValueError("B4c feature compensation must apply only when t1c is missing")
        if feature_compensation.get("feature_level", "deepest_encoder") != "deepest_encoder":
            raise ValueError("B4c feature_compensation.feature_level must be 'deepest_encoder'")
        lambda_delta = feature_compensation.get("lambda_delta", 0.1)
        if isinstance(lambda_delta, bool) or not isinstance(lambda_delta, (int, float)) or lambda_delta < 0:
            raise ValueError("feature_compensation.lambda_delta must be a non-negative number")
        if feature_compensation.get("delta_loss", "l1") != "l1":
            raise ValueError("B4c feature_compensation.delta_loss must be 'l1'")
        if not isinstance(feature_compensation.get("zero_init_output", True), bool):
            raise ValueError("feature_compensation.zero_init_output must be true or false")

    multi_compensation = config.get("multi_scale_compensation", {})
    if not isinstance(multi_compensation, dict):
        raise ValueError("multi_scale_compensation must be a mapping")
    unknown = set(multi_compensation) - _MULTI_SCALE_COMPENSATION_KEYS
    if unknown:
        raise ValueError(
            f"Unknown key(s) in multi_scale_compensation: {', '.join(sorted(unknown))}"
        )
    multi_enabled = multi_compensation.get("enabled", False)
    if not isinstance(multi_enabled, bool):
        raise ValueError("multi_scale_compensation.enabled must be true or false")
    if multi_enabled:
        if not finetune_enabled:
            raise ValueError("B5 multi-scale compensation requires finetune.enabled = true")
        if architecture != "swinunetr":
            raise ValueError("B5 requires model.architecture = 'swinunetr'")
        if compensation_enabled or kd_enabled or output_kd_enabled or feature_kd_enabled:
            raise ValueError("B5 must not enable B4 compensation, output KD, or feature KD")
        if not multi_compensation.get("teacher_checkpoint"):
            raise ValueError("multi_scale_compensation.teacher_checkpoint is required")
        if multi_compensation.get("apply_only_when_missing", "t1c") != "t1c":
            raise ValueError("B5 compensation must apply only when t1c is missing")
        if multi_compensation.get("scales") != _B5_SCALES:
            raise ValueError(f"B5 scales must be exactly {_B5_SCALES}")
        lambda_delta = multi_compensation.get("lambda_delta", 0.1)
        if isinstance(lambda_delta, bool) or not isinstance(lambda_delta, (int, float)) or lambda_delta < 0:
            raise ValueError("multi_scale_compensation.lambda_delta must be non-negative")
        if multi_compensation.get("delta_loss", "l1") != "l1":
            raise ValueError("B5 multi_scale_compensation.delta_loss must be 'l1'")
        if not isinstance(multi_compensation.get("zero_init_output", True), bool):
            raise ValueError("multi_scale_compensation.zero_init_output must be true or false")

    if b6_enabled:
        if architecture != "swinunetr":
            raise ValueError("B6a requires model.architecture = 'swinunetr'")
        if finetune_enabled:
            raise ValueError("B6a uses b6.checkpoint and must not enable finetune")
        if any((kd_enabled, output_kd_enabled, feature_kd_enabled, compensation_enabled, multi_enabled, cross_enabled)):
            raise ValueError("B6a must be the only KD/compensation mode")
        actual = {mask["name"]: float(mask["probability"]) for mask in missing["training_masks"]}
        if actual != {"no_t1c": 1.0}:
            raise ValueError("B6a training must be 100% no_t1c")

    if cross_enabled:
        if not finetune_enabled:
            raise ValueError("Cross-scale compensation requires finetune.enabled = true")
        if architecture != "swinunetr":
            raise ValueError("Cross-scale compensation requires model.architecture = 'swinunetr'")
        if any((kd_enabled, output_kd_enabled, feature_kd_enabled, compensation_enabled, multi_enabled)):
            raise ValueError("Cross-scale compensation must be the only KD/compensation mode")
        cross_mode = cross_compensation.get("mode", "residual_distillation")
        if cross_mode not in ("residual_distillation", "segmentation_only"):
            raise ValueError(
                "cross_scale_compensation.mode must be 'residual_distillation' or "
                "'segmentation_only'"
            )
        if cross_mode == "residual_distillation" and not cross_compensation.get("teacher_checkpoint"):
            raise ValueError("cross_scale_compensation.teacher_checkpoint is required")
        if cross_mode == "segmentation_only":
            forbidden = {
                "teacher_checkpoint", "residual_weights", "lambda_delta", "delta_loss"
            }.intersection(cross_compensation)
            if forbidden:
                raise ValueError(
                    "Segmentation-only cross-scale compensation must not configure: "
                    + ", ".join(sorted(forbidden))
                )
        if cross_compensation.get("apply_only_when_missing", "t1c") != "t1c":
            raise ValueError("Cross-scale compensation applies only when t1c is missing")
        if cross_compensation.get("hidden_channels", 48) != 48:
            raise ValueError("cross_scale_compensation.hidden_channels must be 48")
        if cross_compensation.get("levels", [24, 48, 96]) != [24, 48, 96]:
            raise ValueError("cross_scale_compensation.levels must be [24, 48, 96]")
        if cross_mode == "residual_distillation":
            if cross_compensation.get("residual_weights", {24: 0.40, 48: 0.26, 96: 1.0}) != {
                24: 0.40, 48: 0.26, 96: 1.0
            }:
                raise ValueError("Cross-scale residual weights must be 24=0.40, 48=0.26, 96=1.00")
            if cross_compensation.get("delta_loss", "l1") != "l1":
                raise ValueError("Cross-scale delta_loss must be 'l1'")
        if cross_compensation.get("train_only_compensator", True) is not True:
            raise ValueError("Cross-scale training must optimize only the compensator")
        if cross_mode == "residual_distillation":
            lambda_delta = cross_compensation.get("lambda_delta", 0.1)
            if isinstance(lambda_delta, bool) or not isinstance(lambda_delta, (int, float)) or lambda_delta < 0:
                raise ValueError("cross_scale_compensation.lambda_delta must be non-negative")

    if specialist_enabled:
        model = config.get("model", {})
        training = config.get("training", {})
        checkpoint = config.get("checkpoint", {})
        validation = config.get("validation", {})
        expected_model = {
            "in_channels": 3,
            "out_channels": 3,
            "feature_size": 48,
            "roi_x": 96,
            "roi_y": 96,
            "roi_z": 96,
            "use_checkpoint": True,
        }
        for key, expected in expected_model.items():
            if model.get(key) != expected:
                raise ValueError(f"3-channel specialist requires model.{key} = {expected!r}")
        if model.get("architecture", "swinunetr") != "swinunetr":
            raise ValueError("3-channel specialist requires the standard SwinUNETR architecture")
        if experiment.get("fold") != 2 or experiment.get("seed") != 12345:
            raise ValueError("3-channel specialist requires fold 2 and seed 12345")
        if config.get("data", {}).get("dataset") != "brats2024":
            raise ValueError("3-channel specialist requires the BraTS 2024 target mapping")
        excluded_modality = specialist.get("excluded_modality")
        expected_modalities = SCRATCH_SPECIALIST_MODALITIES.get(excluded_modality)
        if expected_modalities is None:
            raise ValueError("specialist.excluded_modality must be one of t1n, t1c, t2w, or t2f")
        if specialist.get("input_modalities") != expected_modalities:
            raise ValueError(
                f"specialist.input_modalities must be exactly {expected_modalities} when excluding {excluded_modality}"
            )
        if not warm_start_specialist:
            expected_experiment_name = f"{excluded_modality}_missing_3ch_specialist"
            if experiment_name != expected_experiment_name:
                raise ValueError(
                    f"Scratch specialist excluding {excluded_modality} requires experiment.name "
                    f"'{expected_experiment_name}'"
                )
        elif excluded_modality != "t1c":
            raise ValueError("The existing S1/S2 fine-tuning experiments require excluded_modality: t1c")
        expected_scratch = (
            recon_refine.get("init_specialist_checkpoint") is None
            if recon_refine_experiment
            else (False if latent_experiment else not specialist_finetune)
        )
        if specialist.get("initialize_from_scratch") is not expected_scratch:
            raise ValueError(
                "specialist.initialize_from_scratch must be {}".format(
                    str(expected_scratch).lower()
                )
            )
        expected_training = {
            "max_epochs": (
                30
                if experiment_name == T1C_SPECIALIST_RECON_ONLY_FROZEN
                else (100 if warm_start_specialist else 300)
            ),
            "batch_size": 1,
            "workers": 8,
            "optim_name": "adamw",
            "reg_weight": 0.00001,
            "lrschedule": "warmup_cosine",
            "warmup_epochs": 5 if warm_start_specialist else 50,
            "squared_dice": True,
        }
        for key, expected in expected_training.items():
            if training.get(key) != expected:
                raise ValueError(f"3-channel specialist requires training.{key} = {expected!r}")
        optim_lr = training.get("optim_lr")
        if recon_refine_experiment:
            if isinstance(optim_lr, bool) or not isinstance(optim_lr, (int, float)) or optim_lr <= 0:
                raise ValueError("Reconstruction/refinement training.optim_lr must be positive")
        elif optim_lr != (0.00002 if (specialist_finetune or latent_experiment) else 0.0001):
            raise ValueError(
                "3-channel specialist requires training.optim_lr = {!r}".format(
                    0.00002 if (specialist_finetune or latent_experiment) else 0.0001
                )
            )
        if training.get("noamp", False) is not False:
            raise ValueError("3-channel specialist requires AMP (training.noamp: false)")
        expected_validation = {
            "val_every": 5 if warm_start_specialist else 10,
            # The hierarchical 96^3 window-attention mapper cannot safely
            # evaluate four sliding-window patches concurrently on a 20 GiB
            # GPU. This changes inference concurrency only, not predictions.
            "sw_batch_size": (
                4 if calibrated_hierarchical else (1 if hierarchical_experiment else 4)
            ),
            "infer_overlap": 0.5,
        }
        for key, expected in expected_validation.items():
            if validation.get(key) != expected:
                raise ValueError(f"3-channel specialist requires validation.{key} = {expected!r}")
        if enabled:
            raise ValueError("3-channel specialist must not enable modality dropout")
        if sampling:
            raise ValueError("3-channel specialist must use the standard random crop, not tumor-aware sampling")
        if specialist_finetune:
            if revised_crop_experiment:
                if specialist.get("ettc_aware_sampling", False) != crop_sampling_enabled:
                    raise ValueError("specialist.ettc_aware_sampling must match crop_sampling.enabled")
            elif c4_experiment:
                if crop_sampling_enabled:
                    raise ValueError("C4 preserves the specialist's standard crop pipeline")
                if specialist.get("ettc_aware_sampling", False) or specialist.get("lesion_presence", False):
                    raise ValueError("C4 does not enable S1/S2 sampling or presence branches")
            else:
                if not crop_sampling_enabled or crop_sampling != {
                    "enabled": True,
                    "et_ratio": 0.50,
                    "tc_non_et_ratio": 0.30,
                    "background_ratio": 0.20,
                }:
                    raise ValueError("Specialist fine-tuning requires exact ET/TC/background ratios 0.50/0.30/0.20")
                if specialist.get("ettc_aware_sampling") is not True:
                    raise ValueError("Specialist fine-tuning requires ettc_aware_sampling: true")
            if not finetune_enabled:
                raise ValueError("Specialist ET/TC experiments require fine-tuning")
            required_finetune = {
                "checkpoint": SPECIALIST_EPOCH_279_CHECKPOINT,
                "required_epoch": 279,
                "restore_optimizer": False,
                "restore_scheduler": False,
                "restore_epoch": False,
                "train_all_parameters": True,
                "freeze_backbone": False,
                "freeze_decoder": False,
                "freeze_head": False,
            }
            for key, expected in required_finetune.items():
                if finetune.get(key) != expected:
                    raise ValueError(f"Specialist fine-tuning requires finetune.{key} = {expected!r}")
            presence_expected = experiment_name == T1C_SPECIALIST_ETTC_SAMPLING_PRESENCE
            if specialist.get("lesion_presence") is not presence_expected:
                raise ValueError(
                    f"specialist.lesion_presence must be {str(presence_expected).lower()}"
                )
            if presence_expected:
                if specialist.get("presence_loss_weight") != 0.1:
                    raise ValueError("S2 requires specialist.presence_loss_weight = 0.1")
            elif "presence_loss_weight" in specialist:
                raise ValueError("S1 must not configure a presence loss")
        elif recon_refine_experiment:
            if crop_sampling_enabled:
                raise ValueError("The reconstruction/refinement experiment retains uniform random crops")
            if specialist.get("ettc_aware_sampling", False) or specialist.get("lesion_presence", False):
                raise ValueError("The reconstruction/refinement experiment must not enable S1/S2 methods")
            if finetune_enabled:
                raise ValueError(
                    "Use t1c_recon_refine.init_specialist_checkpoint instead of finetune"
                )
        else:
            if crop_sampling_enabled:
                raise ValueError("The baseline specialist must retain uniform random crops")
            if specialist.get("ettc_aware_sampling", False) or specialist.get("lesion_presence", False):
                raise ValueError("The baseline specialist must not enable S1/S2 methods")
        forbidden_modes = {
            "finetune": finetune_enabled and not specialist_finetune,
            "knowledge_distillation": kd_enabled,
            "feature_kd": feature_kd_enabled,
            "output_kd": output_kd_enabled,
            "feature_compensation": compensation_enabled,
            "multi_scale_compensation": multi_enabled,
            "cross_scale_compensation": cross_enabled,
            "b6": b6_enabled,
            "oracle_evaluation": oracle_enabled,
        }
        active_forbidden = [name for name, active in forbidden_modes.items() if active]
        if active_forbidden:
            raise ValueError(
                "3-channel specialist forbids: " + ", ".join(sorted(active_forbidden))
            )
        if validation.get("evaluate_modality_masks_after_training", False):
            raise ValueError("3-channel specialist validation must not apply modality masks")
        if "modality_masks" in validation or "training_validation_masks" in validation:
            raise ValueError("3-channel specialist must not configure validation modality masks")
        if checkpoint.get("save_checkpoint") is not True:
            raise ValueError("3-channel specialist requires checkpoint.save_checkpoint = true")
        if checkpoint.get("selection_condition", "all") != "all":
            raise ValueError("3-channel specialist checkpoint selection condition must be 'all'")
        expected_selection_metric = {
            "t1c": "et_tc_mean",
            "t2f": "wt_dice",
            "t1n": "mean_dice",
            "t2w": "mean_dice",
        }[excluded_modality]
        if experiment_name == T1C_SPECIALIST_RECON_ONLY_FROZEN:
            expected_selection_metric = "reconstruction_mae"
        if checkpoint.get("selection_metric") != expected_selection_metric:
            raise ValueError(
                f"Specialist excluding {excluded_modality} requires checkpoint.selection_metric "
                f"= '{expected_selection_metric}'"
            )
        selection_mode = checkpoint.get("selection_mode", "max")
        expected_mode = (
            "min" if experiment_name == T1C_SPECIALIST_RECON_ONLY_FROZEN else "max"
        )
        if selection_mode != expected_mode:
            raise ValueError(f"checkpoint.selection_mode must be '{expected_mode}'")
    if oracle_enabled:
        if architecture != "swinunetr":
            raise ValueError("Oracle evaluation requires model.architecture = 'swinunetr'")
        if oracle.get("missing_modalities"):
            if compensation_enabled:
                raise ValueError(
                    "Multi-modality oracle localization requires the uncompensated B1 student"
                )
        elif not compensation_enabled:
            raise ValueError(
                "Single-modality T1c oracle evaluation requires the B4c feature-compensated student"
            )

    if feature_kd_enabled:
        if not finetune_enabled:
            raise ValueError("feature distillation requires finetune.enabled = true")
        if architecture != "swinunetr":
            raise ValueError("B4b feature distillation requires model.architecture = 'swinunetr'")
        if kd_enabled or output_kd_enabled:
            raise ValueError("B4b feature distillation must not enable output/logit distillation")
        if not feature_kd.get("teacher_checkpoint"):
            raise ValueError("feature_kd.teacher_checkpoint is required")
        if feature_kd.get("apply_only_when_missing", "t1c") != "t1c":
            raise ValueError("B4b feature distillation must apply only when t1c is missing")
        lambda_feat = feature_kd.get("lambda_feat", 0.1)
        if isinstance(lambda_feat, bool) or not isinstance(lambda_feat, (int, float)) or lambda_feat < 0:
            raise ValueError("feature_kd.lambda_feat must be a non-negative number")
        if feature_kd.get("loss", "l1") != "l1":
            raise ValueError("B4b feature_kd.loss must be 'l1'")
        if feature_kd.get("feature_level", "deepest_encoder") != "deepest_encoder":
            raise ValueError("B4b feature_kd.feature_level must be 'deepest_encoder'")

    if finetune_enabled and not specialist_finetune:
        if not enabled:
            raise ValueError("B4 fine-tuning requires the B1 missing-modality distribution")
        if architecture != "swinunetr":
            raise ValueError("B4 fine-tuning requires model.architecture = 'swinunetr'")
        actual = {mask["name"]: float(mask["probability"]) for mask in missing["training_masks"]}
        if t1c_focused:
            if actual != {"all": 0.5, "no_t1c": 0.5}:
                raise ValueError("T1c-focused training requires exactly all=0.50 and no_t1c=0.50")
            if any((kd_enabled, output_kd_enabled, feature_kd_enabled, compensation_enabled, multi_enabled, cross_enabled)):
                raise ValueError("T1c-focused fine-tuning must not enable KD or compensation")
        elif cross_enabled:
            if actual != {"no_t1c": 1.0}:
                raise ValueError("Cross-scale compensation training must be 100% no_t1c")
        elif actual != _B1_WEIGHTED_PROBABILITIES:
            raise ValueError(f"B4 requires the exact B1-weighted probabilities {_B1_WEIGHTED_PROBABILITIES}")

    validation = config.get("validation", {})
    if not isinstance(validation, dict):
        raise ValueError("validation must be a mapping")
    training_validation_mask = validation.get("training_validation_mask", "all")
    if not isinstance(training_validation_mask, str) or not training_validation_mask:
        raise ValueError("validation.training_validation_mask must be a non-empty mask name")
    training_validation_masks = validation.get("training_validation_masks")
    if training_validation_masks is not None:
        if (
            not isinstance(training_validation_masks, list)
            or not training_validation_masks
            or len(training_validation_masks) != len(set(training_validation_masks))
        ):
            raise ValueError("validation.training_validation_masks must be a non-empty list of unique names")
    if t1c_focused and training_validation_masks != ["all", "no_t1c"]:
        raise ValueError("T1c-focused validation must evaluate exactly [all, no_t1c]")
    if b6_enabled and training_validation_masks != ["all", "no_t1c"]:
        raise ValueError("B6a validation must evaluate exactly [all, no_t1c]")
    evaluate_masks = validation.get("evaluate_modality_masks_after_training", False)
    if not isinstance(evaluate_masks, bool):
        raise ValueError("validation.evaluate_modality_masks_after_training must be true or false")
    if enabled and not evaluate_masks:
        raise ValueError("B1 requires validation.evaluate_modality_masks_after_training = true")
    if evaluate_masks or "modality_masks" in validation:
        masks = validation.get("modality_masks")
        if not isinstance(masks, dict) or not masks:
            raise ValueError("validation.modality_masks must be a non-empty mapping")
        for name, values in masks.items():
            _validate_mask(name, values, "validation mask")
        if enabled and masks != EXPECTED_B1_MASKS:
            raise ValueError(f"B1 validation masks must be exactly {EXPECTED_B1_MASKS}")
        if training_validation_mask not in masks:
            raise ValueError(
                f"validation.training_validation_mask '{training_validation_mask}' is not a validation mask"
            )
        if training_validation_masks is not None and any(name not in masks for name in training_validation_masks):
            raise ValueError("Every training validation condition must name a configured validation mask")

        checkpoint = config.get("checkpoint", {})
        selection = checkpoint.get("selection_condition", "all")
        if selection not in masks:
            raise ValueError(f"checkpoint.selection_condition '{selection}' is not a validation mask")
        expected_selection = "no_t1c" if (cross_enabled or b6_enabled) else "all"
        if selection != expected_selection:
            raise ValueError(f"checkpoint selection condition must be '{expected_selection}'")
        expected_metric = "et_tc_mean" if b6_enabled else "mean_dice"
        if checkpoint.get("selection_metric", "mean_dice") != expected_metric:
            raise ValueError(f"checkpoint.selection_metric must be '{expected_metric}'")
        if t1c_focused and checkpoint.get("save_best_all") is not True:
            raise ValueError("T1c-focused fine-tuning must save best_all.pt")
        if cross_enabled or b6_enabled:
            if checkpoint.get("save_best_no_t1c", True) is not True:
                raise ValueError("Missing-T1c correction experiments must enable save_best_no_t1c")
            if not isinstance(checkpoint.get("save_last", True), bool):
                raise ValueError("checkpoint.save_last must be true or false")
        if not t1c_focused and training_validation_mask != selection:
            raise ValueError("training validation mask and checkpoint selection condition must match")
        if evaluate_masks and not checkpoint.get("save_checkpoint", False):
            raise ValueError("post-training modality evaluation requires checkpoint.save_checkpoint = true")


def load_experiment_config(path):
    with open(path, encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    validate_experiment_config(config)
    return config


def config_to_argparse_defaults(config):
    """Map the small nested YAML schema onto the repository's existing argparse API."""
    defaults = {}
    allowed_sections = set(_SECTION_ARGUMENTS) | {
        "specialist",
        "crop_sampling",
        "missing_modality",
        "sampling",
        "finetune",
        "knowledge_distillation",
        "feature_kd",
        "output_kd",
        "feature_compensation",
        "multi_scale_compensation",
        "cross_scale_compensation",
        "b6",
        "t1c_recon_refine",
        "debug",
        "diagnostics",
        "latent_t1c_completion",
        "specialist_unfreeze",
        "oracle_evaluation",
        "contrastive",
        "eval_only",
    }
    unknown_sections = set(config) - allowed_sections
    if unknown_sections:
        raise ValueError(f"Unknown YAML section(s): {', '.join(sorted(unknown_sections))}")

    for section, mapping in _SECTION_ARGUMENTS.items():
        values = config.get(section, {})
        if not isinstance(values, dict):
            raise ValueError(f"{section} must be a mapping")
        special = set()
        if section == "validation":
            special = {
                "training_validation_mask",
                "training_validation_masks",
                "evaluate_modality_masks_after_training",
                "modality_masks",
            }
        elif section == "checkpoint":
            special = {"selection_condition", "selection_metric", "selection_mode"}
        if section == "model":
            special = {"b3"}
        unknown = set(values) - set(mapping) - special
        if unknown:
            raise ValueError(f"Unknown key(s) in {section}: {', '.join(sorted(unknown))}")
        for yaml_key, argument_name in mapping.items():
            if yaml_key in values:
                defaults[argument_name] = values[yaml_key]

    defaults["missing_modality"] = config.get("missing_modality", {"enabled": False})
    defaults["specialist"] = {"enabled": False, **config.get("specialist", {})}
    if "t1c_recon_refine" in config:
        defaults["t1c_recon_refine"] = {
            "enabled": False,
            "enable_t1c_reconstruction": True,
            "enable_refinement": True,
            "lambda_recon": 0.1,
            "lambda_refine": 0.5,
            "reconstruction_deep_supervision": True,
            "reconstruction_loss_weights": {"low": 0.2, "mid": 0.3, "full": 0.5},
            "freeze_pretrained_specialist": False,
            "use_reconstruction_features_for_refinement": False,
            "reconstruction_init_checkpoint": None,
            **config["t1c_recon_refine"],
        }
    if "debug" in config:
        defaults["debug"] = {
            "debug_gradients": False,
            "debug_parameter_updates": False,
            **config["debug"],
        }
    if "latent_t1c_completion" in config:
        defaults["latent_t1c_completion"] = {
            "enabled": False,
            "freeze_pretrained_specialist": False,
            "scales": ["24", "48", "96"],
            "lambda_latent": 0.1,
            "latent_scale_weights": {"24": 0.2, "48": 0.3, "96": 0.5},
            "latent_beta": 1.0,
            "debug_latent_scales": False,
            "architecture": "residual_attention",
            **config["latent_t1c_completion"],
        }
    if "specialist_unfreeze" in config:
        defaults["specialist_unfreeze"] = {
            "enabled": False,
            "start_epoch": 20,
            "modules": ["late_decoder", "segmentation_head"],
            "lr": 0.000002,
            **config["specialist_unfreeze"],
        }
    if "crop_sampling" in config:
        defaults["crop_sampling"] = {"enabled": False, **config["crop_sampling"]}
    if "diagnostics" in config:
        defaults["diagnostics"] = {
            "crop_sampling": {**CROP_DIAGNOSTIC_DEFAULTS, **config["diagnostics"].get("crop_sampling", {})}
        }
    if "lesion_presence" in config.get("specialist", {}):
        presence_enabled = bool(config["specialist"]["lesion_presence"])
        defaults["lesion_presence"] = {"enabled": presence_enabled}
        if presence_enabled:
            defaults["lesion_presence"]["loss_weight"] = config["specialist"].get(
                "presence_loss_weight", 0.1
            )
    if "sampling" in config:
        defaults["sampling"] = dict(config["sampling"])
    if "eval_only" in config:
        defaults["eval_only"] = config["eval_only"]
    if "oracle_evaluation" in config:
        defaults["oracle_evaluation"] = {
            "enabled": False,
            "missing_modality": "t1c",
            "t1c_channel_index": 1,
            "localization": {
                "enabled": False,
                "progressive": False,
                "per_scale": False,
            },
            "diagnostics": {
                "print_feature_shapes": True,
                "verify_inputs": True,
                "verify_oracle_identity": True,
            },
            **config["oracle_evaluation"],
        }
    defaults["b3"] = config.get("model", {}).get("b3")
    validation = config.get("validation", {})
    defaults["training_validation_mask"] = validation.get("training_validation_mask", "all")
    defaults["training_validation_masks"] = validation.get("training_validation_masks")
    defaults["evaluate_modality_masks_after_training"] = validation.get(
        "evaluate_modality_masks_after_training", False
    )
    defaults["validation_modality_masks"] = validation.get("modality_masks", {})
    checkpoint = config.get("checkpoint", {})
    defaults["selection_condition"] = checkpoint.get("selection_condition", "all")
    defaults["selection_metric"] = checkpoint.get("selection_metric", "mean_dice")
    defaults["selection_mode"] = checkpoint.get("selection_mode", "max")
    defaults["finetune"] = {"enabled": False, **config.get("finetune", {})}
    if "contrastive" in config:
        defaults["contrastive"] = {"enabled": False, **config["contrastive"]}
    defaults["knowledge_distillation"] = {
        "enabled": False,
        "apply_only_when_missing": "t1c",
        "lambda_kd": 0.5,
        "region_weights": {"et": 1.0, "tc": 1.0, "wt": 0.25},
        **config.get("knowledge_distillation", {}),
    }
    # Do not add B4b-only argparse attributes to legacy configurations.  The
    # runtime uses getattr fallbacks, keeping old resolved configs unchanged.
    if "feature_kd" in config:
        defaults["feature_kd"] = {
            "enabled": False,
            "apply_only_when_missing": "t1c",
            "lambda_feat": 0.1,
            "loss": "l1",
            "feature_level": "deepest_encoder",
            **config["feature_kd"],
        }
    if "output_kd" in config:
        defaults["output_kd"] = {"enabled": False, **config["output_kd"]}
    if "feature_compensation" in config:
        defaults["feature_compensation"] = {
            "enabled": False,
            "apply_only_when_missing": "t1c",
            "feature_level": "deepest_encoder",
            "lambda_delta": 0.1,
            "delta_loss": "l1",
            "zero_init_output": True,
            **config["feature_compensation"],
        }
    if "multi_scale_compensation" in config:
        defaults["multi_scale_compensation"] = {
            "enabled": False,
            "apply_only_when_missing": "t1c",
            "lambda_delta": 0.1,
            "delta_loss": "l1",
            "zero_init_output": True,
            **config["multi_scale_compensation"],
        }
    if "cross_scale_compensation" in config:
        cross_values = config["cross_scale_compensation"]
        cross_defaults = {
            "enabled": False,
            "mode": "residual_distillation",
            "apply_only_when_missing": "t1c",
            "hidden_channels": 48,
            "levels": [24, 48, 96],
            "train_only_compensator": True,
        }
        if cross_values.get("mode", "residual_distillation") != "segmentation_only":
            cross_defaults.update(
                {
                    "residual_weights": {24: 0.40, 48: 0.26, 96: 1.0},
                    "lambda_delta": 0.1,
                    "delta_loss": "l1",
                }
            )
        defaults["cross_scale_compensation"] = {**cross_defaults, **cross_values}
    if "b6" in config:
        defaults["b6"] = {
            "enabled": False,
            "correction_condition": "no_t1c",
            "feature_level": 96,
            "hidden_channels": [32, 32, 16],
            "bce_weight": 0.5,
            "delta_reg_weight": 1e-4,
            **config["b6"],
        }
    return defaults


def save_resolved_config(args):
    """Save all effective argparse and B1 settings next to logs/checkpoints."""
    os.makedirs(args.logdir, exist_ok=True)
    excluded = {"gpu", "ngpus_per_node"}
    resolved = {key: value for key, value in sorted(vars(args).items()) if key not in excluded}
    with open(os.path.join(args.logdir, "config.yaml"), "w", encoding="utf-8") as stream:
        yaml.safe_dump(resolved, stream, sort_keys=False)


def log_experiment_config(args):
    missing = getattr(args, "missing_modality", {"enabled": False})
    enabled = missing.get("enabled", False)
    print("Experiment:", getattr(args, "experiment_name", "baseline"))
    print("Fold:", args.fold)
    specialist = getattr(args, "specialist", {})
    if specialist.get("enabled", False):
        print(
            "Channel order:",
            ", ".join(
                f"{index}={name}"
                for index, name in enumerate(specialist["input_modalities"])
            ),
        )
    else:
        print("Channel order: 0=t1n, 1=t1c, 2=t2w, 3=t2f")
    print("Missing modality training:", "enabled" if enabled else "disabled")
    sampling = getattr(args, "sampling", {})
    if sampling.get("strategy") == "tumor_aware":
        print("Training crop strategy: tumor-aware")
        print("Tumor/background sampling ratio: {}:{}".format(sampling["pos"], sampling["neg"]))
        print("ROI: {}x{}x{}".format(args.roi_x, args.roi_y, args.roi_z))
        print("Segmentation loss: Dice")
    crop_sampling = getattr(args, "crop_sampling", {})
    if crop_sampling.get("enabled", False) and crop_sampling.get("strategy") == "tumor_aware":
        print("Training crop strategy: four-category raw-label centers")
        print("Requested crop-center probabilities:", crop_sampling["probabilities"])
    elif crop_sampling.get("enabled", False):
        print("Training crop strategy: ET/TC-aware raw-label centers")
        print(
            "ET/TC-non-ET/background ratios: {:.2f}/{:.2f}/{:.2f}".format(
                crop_sampling["et_ratio"],
                crop_sampling["tc_non_et_ratio"],
                crop_sampling["background_ratio"],
            )
        )
    lesion_presence = getattr(args, "lesion_presence", {})
    if crop_sampling.get("enabled", False) or lesion_presence.get("enabled", False):
        print("Lesion-presence auxiliary task:", "enabled" if lesion_presence.get("enabled", False) else "disabled")
        if lesion_presence.get("enabled", False):
            print("Presence loss weight:", lesion_presence["loss_weight"])
    if enabled:
        print("Strategy:", missing["strategy"])
        print("Training masks:")
        for mask in missing["training_masks"]:
            print("  {:8s} {} p={:.3f}".format(mask["name"], mask["values"], mask["probability"]))
    finetune = getattr(args, "finetune", {"enabled": False})
    kd = getattr(args, "knowledge_distillation", {"enabled": False})
    feature_kd = getattr(args, "feature_kd", {"enabled": False})
    feature_compensation = getattr(args, "feature_compensation", {"enabled": False})
    multi_compensation = getattr(args, "multi_scale_compensation", {"enabled": False})
    cross_compensation = getattr(args, "cross_scale_compensation", {"enabled": False})
    b6 = getattr(args, "b6", {"enabled": False})
    print("Fine-tuning initialization:", finetune.get("checkpoint") if finetune.get("enabled", False) else "disabled")
    print("Output knowledge distillation:", "enabled" if kd.get("enabled", False) else "disabled")
    if feature_kd.get("enabled", False):
        print("B4b feature KD enabled")
    print(
        "B4c feature compensation:",
        "enabled" if feature_compensation.get("enabled", False) else "disabled",
    )
    print(
        "B5 selective multi-scale compensation:",
        "enabled" if multi_compensation.get("enabled", False) else "disabled",
    )
    print(
        "Frozen cross-scale T1c compensation:",
        "enabled" if cross_compensation.get("enabled", False) else "disabled",
    )
    print("B6a T1c residual head:", "enabled" if b6.get("enabled", False) else "disabled")
