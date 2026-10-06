"""Checkpoint-backed two-condition B4c smoke test; never starts full training."""

from types import SimpleNamespace

import torch
from monai.losses import DiceLoss
from monai.networks.nets import SwinUNETR

from models import build_model
from trainer import train_epoch
from utils.checkpoint import load_model_weights
from utils.config import config_to_argparse_defaults, load_experiment_config


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("B4c checkpoint/AMP smoke test requires a CUDA GPU")

    values = config_to_argparse_defaults(load_experiment_config("configs/b4c_feature_compensation_fold2.yaml"))
    # Keep checkpoint compatibility while reducing the smoke crop from 96 to 64.
    values.update(roi_x=64, roi_y=64, roi_z=64, rank=0, distributed=False, batch_size=1, max_epochs=1)
    args = SimpleNamespace(**values)
    args.amp = True

    student = build_model(args)
    teacher = build_model(args, use_checkpoint=False, feature_compensation=False)
    load_model_weights(args.finetune["checkpoint"], student, fold=args.fold, role="B4c smoke student")
    load_model_weights(
        args.feature_compensation["teacher_checkpoint"], teacher, fold=args.fold, role="B4c smoke teacher"
    )
    student.cuda()
    teacher.requires_grad_(False).eval().cuda()
    optimizer = torch.optim.AdamW(student.parameters(), lr=2e-5, weight_decay=1e-5)
    scaler = torch.cuda.amp.GradScaler()
    loss_func = DiceLoss(to_onehot_y=False, sigmoid=True, squared_pred=True)

    full = torch.randn(1, 4, 64, 64, 64, device="cuda")
    masked = full.clone()
    masked[:, 1] = 0
    decoder5_inputs = []
    hook = student.decoder5.register_forward_pre_hook(
        lambda _module, inputs: decoder5_inputs.append(inputs[0])
    )
    with torch.no_grad():
        _, state = student(
            masked, modality_mask=torch.tensor([[1, 0, 1, 1]], device="cuda"),
            return_compensation=True,
        )
    hook.remove()
    assert state["student_feature"].shape == (1, 768, 2, 2, 2)
    assert state["delta_pred"].shape == state["student_feature"].shape
    assert state["compensated_feature"].shape == state["student_feature"].shape
    assert torch.equal(state["delta_pred"], torch.zeros_like(state["delta_pred"]))
    assert torch.equal(state["compensated_feature"], state["student_feature"])
    assert decoder5_inputs[0] is state["compensated_feature"]

    # With T1c present, B4c dispatches to the exact inherited stock forward.
    with torch.no_grad():
        all_mask = torch.tensor([[1, 1, 1, 1]], device="cuda")
        conditional_all = student(full, modality_mask=all_mask)
        stock_all = SwinUNETR.forward(student, full)
    assert torch.allclose(conditional_all, stock_all, rtol=0.0, atol=0.0)

    gradient_stats = {"student": False, "compensation": False}
    hooks = []
    for name, parameter in student.named_parameters():
        key = "compensation" if name.startswith("feature_compensation.") else "student"
        hooks.append(
            parameter.register_hook(
                lambda gradient, key=key: gradient_stats.__setitem__(
                    key, gradient_stats[key] or bool(torch.count_nonzero(gradient).item())
                )
            )
        )
    try:
        for name, mask in (
            ("no_t1c", [1, 0, 1, 1]),
            ("all", [1, 1, 1, 1]),
            ("no_t1n", [0, 1, 1, 1]),
            ("no_t2w", [1, 1, 0, 1]),
            ("no_t2f", [1, 1, 1, 0]),
        ):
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
            metrics = args._last_train_metrics
            expected_active = int(name == "no_t1c")
            assert metrics["teacher_calls"] == expected_active
            assert metrics["kd_batches"] == expected_active
            if expected_active:
                assert metrics["teacher_feature_shape"] == metrics["student_feature_shape"]
                assert metrics["student_feature_shape"] == (1, 768, 2, 2, 2)
                assert abs(metrics["weighted_delta_loss"] - 0.1 * metrics["delta_loss"]) < 1e-5
                assert abs(
                    metrics["total_loss"] - metrics["segmentation_loss"] - metrics["weighted_delta_loss"]
                ) < 1e-5
                assert gradient_stats["student"] and gradient_stats["compensation"]
            else:
                assert metrics["feature_compensation_active"] is False
                assert metrics["delta_loss"] == 0.0
                assert metrics["weighted_delta_loss"] == 0.0
                assert metrics["total_loss"] == metrics["segmentation_loss"]
    finally:
        for item in hooks:
            item.remove()

    assert all(not parameter.requires_grad for parameter in teacher.parameters())
    assert all(parameter.grad is None for parameter in teacher.parameters())
    assert args.feature_kd["enabled"] is False
    assert args.output_kd["enabled"] is False

    # Inference is student-only: remove the teacher and exercise every mask.
    del teacher
    student.eval()
    with torch.no_grad():
        for mask in (
            [1, 1, 1, 1], [0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]
        ):
            inference_input = torch.randn(1, 4, 64, 64, 64, device="cuda")
            mask_tensor = torch.tensor([mask], device="cuda")
            inference_input.mul_(mask_tensor.view(1, 4, 1, 1, 1))
            output = student(inference_input, modality_mask=mask_tensor)
            assert output.shape == (1, 3, 64, 64, 64)

    print(
        "B4c smoke test passed: checkpoints, AMP, decoder injection, all/other-mask bypass, "
        "gradients, loss arithmetic, and teacher-free inference"
    )


if __name__ == "__main__":
    main()
