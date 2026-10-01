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
from tensorboardX import SummaryWriter
from torch.cuda.amp import autocast
from models import supports_modality_mask
from utils.checkpoint import load_checkpoint_file, save_training_checkpoint
from utils.modality import apply_fixed_modality_mask, apply_random_modality_mask
from utils.utils import AverageMeter, distributed_all_gather

from monai.data import decollate_batch


def _legacy_validation_mask(args):
    dc = getattr(args, "drop_channel", -1)
    if dc is None or dc < 0:
        return None
    mask = [1] * getattr(args, "in_channels", 4)
    mask[dc] = 0
    return mask


def train_epoch(model, loader, optimizer, scaler, epoch, loss_func, args):
    model.train()
    start_time = time.time()
    run_loss = AverageMeter()
    mask_counts = {mask["name"]: 0 for mask in getattr(args, "missing_modality", {}).get("training_masks", [])}
    for idx, batch_data in enumerate(loader):
        if isinstance(batch_data, list):
            data, target = batch_data
        else:
            data, target = batch_data["image"], batch_data["label"]
        data, target = data.cuda(args.rank), target.cuda(args.rank)
        data, batch_mask_counts, sample_masks = apply_random_modality_mask(
            data, getattr(args, "missing_modality", {"enabled": False}), return_mask=True
        )
        for name, count in batch_mask_counts.items():
            mask_counts[name] += count
        for param in model.parameters():
            param.grad = None
        with autocast(enabled=args.amp):
            if supports_modality_mask(model):
                logits = model(data, modality_mask=sample_masks)
            else:
                logits = model(data)
            loss = loss_func(logits, target)
        if args.amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        if args.distributed:
            loss_list = distributed_all_gather([loss], out_numpy=True, is_valid=idx < loader.sampler.valid_length)
            run_loss.update(
                np.mean(np.mean(np.stack(loss_list, axis=0), axis=0), axis=0), n=args.batch_size * args.world_size
            )
        else:
            run_loss.update(loss.item(), n=args.batch_size)
        if args.rank == 0:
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

    with torch.no_grad():
        for idx, batch_data in enumerate(loader):
            data, target = batch_data["image"], batch_data["label"]
            data, target = data.cuda(args.rank), target.cuda(args.rank)
            if modality_mask is not None:
                data = apply_fixed_modality_mask(data, modality_mask)
            with autocast(enabled=args.amp):
                if supports_modality_mask(model) and modality_mask is not None:
                    mask = data.new_tensor(modality_mask).view(1, -1)
                    logits = model_inferer(data, modality_mask=mask)
                else:
                    logits = model_inferer(data)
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


def validate_modality_conditions(
    model, loader, epoch, acc_func, args, model_inferer, post_sigmoid, post_pred, conditions=None
):
    if conditions is None:
        conditions = _post_training_validation_conditions(args)
    results = {}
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


def _metrics_record(epoch, results):
    record = {"epoch": epoch}
    for name, values in results.items():
        record[name] = {
            "ET": float(values[2]),
            "TC": float(values[0]),
            "WT": float(values[1]),
            "mean": float(np.mean(values)),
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


def _save_validation_metrics(epoch, results, args, filename=None):
    metrics_dir = os.path.join(args.logdir, "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    filename = filename or "epoch_{:04d}.json".format(epoch)
    path = os.path.join(metrics_dir, filename)
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(_metrics_record(epoch, results), stream, indent=2)
    print("Saved validation metrics", path)


def save_checkpoint(model, epoch, args, filename="model.pt", best_acc=0, optimizer=None, scheduler=None):
    state_dict = model.state_dict() if not args.distributed else model.module.state_dict()
    save_dict = {"epoch": epoch, "best_acc": best_acc, "state_dict": state_dict}
    if optimizer is not None:
        save_dict["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        save_dict["scheduler"] = scheduler.state_dict()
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
            print("Evaluation time {:.2f}s".format(time.time() - epoch_time))
            if args.config is not None:
                _save_validation_metrics(0, validation_results, args)
        selection = getattr(args, "selection_condition", "all")
        if selection not in validation_results:
            selection = next(iter(validation_results))
        return float(np.mean(validation_results[selection]))

    writer = None
    if args.logdir is not None and args.rank == 0:
        writer = SummaryWriter(log_dir=args.logdir)
        if args.rank == 0:
            print("Writing Tensorboard logs to ", args.logdir)
    if initial_best_metric is None:
        val_acc_max = -float("inf") if getattr(args, "evaluate_modality_masks_after_training", False) else 0.0
    else:
        val_acc_max = float(initial_best_metric)
    best_epoch = -1 if initial_best_epoch is None else int(initial_best_epoch)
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
            model, train_loader, optimizer, scaler=scaler, epoch=epoch, loss_func=loss_func, args=args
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
        b_new_best = False
        if (epoch + 1) % args.val_every == 0:
            if args.distributed:
                torch.distributed.barrier()
            epoch_time = time.time()
            validation_results = validate_modality_conditions(
                model,
                val_loader,
                epoch,
                acc_func,
                args,
                model_inferer,
                post_sigmoid,
                post_pred,
                conditions=[_training_validation_condition(args)],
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
                if args.config is not None:
                    _save_validation_metrics(epoch, validation_results, args)
                _log_validation_summary(epoch, validation_results, args)
                val_avg_acc = np.mean(val_acc)
                if val_avg_acc > val_acc_max:
                    print("new best ({:.6f} --> {:.6f}). ".format(val_acc_max, val_avg_acc))
                    val_acc_max = val_avg_acc
                    best_epoch = epoch
                    b_new_best = True
                    if args.rank == 0 and args.logdir is not None and args.save_checkpoint:
                        save_checkpoint(
                            model, epoch, args, best_acc=val_acc_max, optimizer=optimizer, scheduler=scheduler
                        )
            if args.rank == 0 and args.logdir is not None and args.save_checkpoint:
                save_checkpoint(model, epoch, args, best_acc=val_acc_max, filename="model_final.pt")
                if b_new_best:
                    print("Copying to model.pt new best model!!!!")
                    shutil.copyfile(os.path.join(args.logdir, "model_final.pt"), os.path.join(args.logdir, "model.pt"))

        if scheduler is not None:
            scheduler.step()
        if args.rank == 0 and args.logdir is not None and args.save_checkpoint:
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
        best_checkpoint_path = os.path.join(args.logdir, "model.pt")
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
                "Loaded best full-modality checkpoint for post-training evaluation: "
                f"epoch={best_epoch}, mean_dice={float(checkpoint.get('best_acc', val_acc_max)):.6f}"
            )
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
            _save_validation_metrics(
                best_epoch, post_training_results, args, filename="post_training_best_checkpoint.json"
            )

    print("Training Finished !, Best Accuracy: ", val_acc_max)

    return val_acc_max
