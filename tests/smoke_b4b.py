"""Two-batch B4b GPU smoke test; this never starts the training pipeline."""

from types import SimpleNamespace

import torch
from monai.losses import DiceLoss

from models import build_model
from trainer import train_epoch
from utils.checkpoint import load_model_weights
from utils.config import config_to_argparse_defaults, load_experiment_config


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("B4b checkpoint/AMP smoke test requires a CUDA GPU")

    values = config_to_argparse_defaults(load_experiment_config("configs/b4b_feature_kd_fold2.yaml"))
    # 64 is the smallest practical smoke volume (the bottleneck is 2x2x2).
    values.update(roi_x=64, roi_y=64, roi_z=64, rank=0, distributed=False, batch_size=1, max_epochs=1)
    args = SimpleNamespace(**values)
    args.amp = True
    args.finetune = dict(args.finetune)
    args.feature_kd = dict(args.feature_kd)

    student = build_model(args).cuda()
    teacher = build_model(args, use_checkpoint=False)
    load_model_weights(args.finetune["checkpoint"], student, fold=args.fold, role="smoke student")
    load_model_weights(args.feature_kd["teacher_checkpoint"], teacher, fold=args.fold, role="smoke teacher")
    teacher.requires_grad_(False).eval().cuda()
    optimizer = torch.optim.AdamW(student.parameters(), lr=2e-5, weight_decay=1e-5)
    scaler = torch.cuda.amp.GradScaler()
    loss_func = DiceLoss(to_onehot_y=False, sigmoid=True, squared_pred=True)

    # train_epoch intentionally clears parameter.grad after each epoch, so
    # observe gradients during backward instead of inspecting them afterward.
    student_gradient_stats = {"non_none": 0, "non_zero": False}

    def record_student_gradient(gradient):
        student_gradient_stats["non_none"] += 1
        student_gradient_stats["non_zero"] |= bool(torch.count_nonzero(gradient).item())

    gradient_hooks = [
        parameter.register_hook(record_student_gradient)
        for parameter in student.parameters()
        if parameter.requires_grad
    ]

    try:
        for name, mask in (("no_t1c", [1, 0, 1, 1]), ("all", [1, 1, 1, 1])):
            student_gradient_stats.update(non_none=0, non_zero=False)
            args.missing_modality = {
                "enabled": True,
                "strategy": "random_single_drop",
                "training_masks": [{"name": name, "values": mask, "probability": 1.0}],
            }
            batch = {
                "image": torch.randn(1, 4, 64, 64, 64),
                "label": (torch.rand(1, 3, 64, 64, 64) > 0.8).float(),
            }
            train_epoch(student, [batch], optimizer, scaler, 0, loss_func, args, teacher=teacher)
            assert student_gradient_stats["non_none"] > 0
            assert student_gradient_stats["non_zero"]

            metrics = args._last_train_metrics
            expected_active = int(name == "no_t1c")
            assert metrics["kd_batches"] == expected_active
            assert metrics["teacher_calls"] == expected_active
            if expected_active:
                print("Selected feature tensor: dec4 (encoder10 output)")
                print("Teacher feature shape:", metrics["teacher_feature_shape"])
                print("Student feature shape:", metrics["student_feature_shape"])
                assert metrics["teacher_feature_shape"] == metrics["student_feature_shape"]
                assert abs(
                    metrics["total_loss"]
                    - metrics["segmentation_loss"]
                    - metrics["weighted_feature_kd_loss"]
                ) < 1e-5
            else:
                assert metrics["feature_kd_loss"] == 0.0
                assert metrics["total_loss"] == metrics["segmentation_loss"]
    finally:
        for hook in gradient_hooks:
            hook.remove()

    assert all(not parameter.requires_grad for parameter in teacher.parameters())
    assert all(parameter.grad is None for parameter in teacher.parameters())
    assert args.output_kd["enabled"] is False
    print("B4b smoke test passed: AMP/checkpointing, backward, activation gating, loss arithmetic")


if __name__ == "__main__":
    main()
