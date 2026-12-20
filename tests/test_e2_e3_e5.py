import json
import io
import copy
import tempfile
from pathlib import Path

import numpy as np
import torch
from monai.data import MetaTensor

from experiment_components import E5Auxiliary, TverskyLoss
from experiments import _Tee, _validate_failed_start_retry, read_config
from optimizers.lr_scheduler import LinearWarmupCosineAnnealingLR
from shared_evaluation import scan_metrics, summarize
from utils.data_utils import RandE2Cropd


def test_e2_exclusive_centers_and_reproducibility():
    label = np.zeros((1, 8, 8, 8), dtype=np.uint8)
    label[0, 3, 3, 3] = 3
    label[0, 4, 4, 4] = 1
    label[0, 2, 2, 2] = 2
    ratios = {"et": .4, "tc_non_et": .3, "non_target": .3}
    sampler = RandE2Cropd(("image", "label"), "label", (4, 4, 4), ratios)
    sample = {"image": np.zeros((3, 8, 8, 8)), "label": label}
    sampler.set_random_state(seed=123)
    first = [(out["crop_requested_category"], out["crop_category"], tuple(out["crop_selected_voxel"]))
             for out in (sampler(sample) for _ in range(20))]
    sampler.set_random_state(seed=123)
    second = [(out["crop_requested_category"], out["crop_category"], tuple(out["crop_selected_voxel"]))
              for out in (sampler(sample) for _ in range(20))]
    assert first == second
    for requested, actual, center in first:
        raw = label[(0, *center)]
        assert (actual == "et" and raw == 3) or (actual == "tc_non_et" and raw == 1) or (actual == "non_target" and raw in (0, 2))
    empty = sample.copy(); empty["label"] = np.zeros_like(label)
    sampler.set_random_state(seed=3)
    assert sampler(empty)["crop_category"] == "non_target"


def test_tversky_penalties_and_empty_reference():
    target = torch.tensor([[[[[1., 1., 0.]]]]]).expand(1, 3, 1, 1, 3)
    loss = TverskyLoss()
    perfect = torch.tensor([[[[[12., 12., -12.]]]]]).expand_as(target)
    fp = torch.tensor([[[[[12., 12., 12.]]]]]).expand_as(target)
    fn = torch.tensor([[[[[12., -12., -12.]]]]]).expand_as(target)
    assert loss(perfect, target) < .001
    assert loss(fp, target) > loss(fn, target)
    empty = torch.zeros_like(target)
    assert torch.isfinite(loss(fp, empty))
    assert loss(fp, empty) > loss(perfect * -1, empty)


def test_e5_pairs_and_gradient():
    aux = E5Auxiliary(channels=4, dimension=8, samples=16)
    features = torch.randn(1, 4, 4, 4, 4, requires_grad=True)
    target = torch.zeros(1, 3, 4, 4, 4)
    target[:, 1, :2] = 1
    target[:, 0, :2] = 1
    target[:, 2, :2] = 1
    loss, stats = aux(features, target)
    assert torch.isfinite(loss)
    assert stats["valid_anchors"] > 0 and stats["valid_positive_pairs"] > 0
    loss.backward()
    assert features.grad is not None and features.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in aux.parameters())
    solo = torch.zeros_like(target)
    zero, stats = aux(features.detach(), solo)
    assert zero == 0 and stats["valid_anchors"] == 0


def test_e5_monai_metatensor_sampling():
    aux = E5Auxiliary(channels=4, dimension=8, samples=16)
    features = MetaTensor(torch.randn(1, 4, 4, 4, 4, requires_grad=True))
    target = torch.zeros(1, 3, 4, 4, 4)
    target[:, 1, :2] = 1
    target[:, 0, :2] = 1
    target[:, 2, :2] = 1
    loss, stats = aux(features, MetaTensor(target))
    assert torch.isfinite(loss)
    assert stats["valid_positive_pairs"] > 0
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in aux.parameters())


def test_shared_metrics_and_configs():
    ref = torch.zeros(3, 2, 2, 2, dtype=torch.bool)
    pred = ref.clone(); pred[2, 0, 0, 0] = True
    row = scan_metrics(pred, ref, "scan")
    assert row["ET"]["prediction_on_negative"] is True
    assert row["ET"]["dice"] is None
    summary = summarize([row])
    assert summary["regions"]["ET"]["negative_scans_with_prediction"] == 1
    for name in ("e2", "e3", "e5"):
        cfg = read_config(f"configs/{name}_fold2.yaml")
        assert cfg["experiment"]["seed"] == 12345
        assert cfg["training"]["max_epochs"] == 100
        assert cfg["output"]["directory"] == f"runs/{name}_100ep_fold2"


def test_specialist_checkpoint_metadata_and_input_shape():
    checkpoint = Path("runs/t1c_missing_3ch_specialist/fold_2/best_et_tc.pt")
    if not checkpoint.exists():
        return  # A fresh checkout must supply the checkpoint before training.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    assert state["epoch"] == 279
    assert tuple(state["state_dict"]["swinViT.patch_embed.proj.weight"].shape) == (48, 3, 2, 2, 2)


def test_training_log_tee():
    console, logfile = io.StringIO(), io.StringIO()
    tee = _Tee(console, logfile)
    tee.write("epoch 0\n")
    tee.flush()
    assert console.getvalue() == logfile.getvalue() == "epoch 0\n"


def test_retry_guard_only_accepts_pre_epoch_output():
    import yaml
    cfg = read_config("configs/e5_fold2.yaml")
    with tempfile.TemporaryDirectory() as temporary:
        output = Path(temporary)
        (output / "config.yaml").write_text(yaml.safe_dump(cfg))
        (output / "training.log").write_text("failed during first batch\n")
        _validate_failed_start_retry(output, cfg)
        (output / "training.jsonl").write_text('{"epoch": 0}\n')
        try:
            _validate_failed_start_retry(output, cfg)
        except ValueError:
            pass
        else:
            raise AssertionError("Retry must refuse completed epochs")


def test_100_epoch_scheduler_and_resume():
    schedules = []
    for name in ("e2", "e3", "e5"):
        cfg = read_config(f"configs/{name}_fold2.yaml")
        parameter = torch.nn.Parameter(torch.zeros(()))
        optimizer = torch.optim.AdamW([parameter], lr=cfg["training"]["learning_rate"])
        scheduler = LinearWarmupCosineAnnealingLR(
            optimizer, cfg["training"]["warmup_epochs"], cfg["training"]["max_epochs"]
        )
        rates = []
        for epoch in range(100):
            rates.append(optimizer.param_groups[0]["lr"])
            parameter.grad = torch.ones_like(parameter)
            optimizer.step()
            scheduler.step()
            if epoch == 36:
                saved_optimizer, saved_scheduler = copy.deepcopy(optimizer.state_dict()), copy.deepcopy(scheduler.state_dict())
        schedules.append(rates)
        assert np.isclose(rates[0], 0)
        assert np.isclose(rates[4], 2e-5)
        assert 0 < rates[49] < 2e-5
        assert rates[99] > 0
        assert np.isclose(optimizer.param_groups[0]["lr"], 0)
        assert scheduler.last_epoch == 100

        resumed_parameter = torch.nn.Parameter(torch.zeros(()))
        resumed_optimizer = torch.optim.AdamW([resumed_parameter], lr=2e-5)
        resumed_scheduler = LinearWarmupCosineAnnealingLR(resumed_optimizer, 5, 100)
        resumed_optimizer.load_state_dict(saved_optimizer)
        resumed_scheduler.load_state_dict(saved_scheduler)
        assert np.isclose(resumed_optimizer.param_groups[0]["lr"], rates[37])
        resumed_rates = []
        for _ in range(37, 100):
            resumed_rates.append(resumed_optimizer.param_groups[0]["lr"])
            resumed_parameter.grad = torch.ones_like(resumed_parameter)
            resumed_optimizer.step()
            resumed_scheduler.step()
        assert np.allclose(resumed_rates, rates[37:])
    assert np.allclose(schedules[0], schedules[1])
    assert np.allclose(schedules[1], schedules[2])
