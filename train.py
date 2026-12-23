from collections import defaultdict
from contextlib import nullcontext
from itertools import islice

import hydra
import torch
import torch.distributed as dist
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

import utils


@torch.no_grad()
def validate(model, loader, criterion, evaluate, visualize, cfg, device, writer, step):
    model.eval()
    totals = defaultdict(float)
    count = 0

    # Shards can have different lengths. Sync buffers once and bypass DDP forward.
    utils.sync_buffers(model)
    for i, batch in enumerate(islice(loader, cfg.max_batches)):
        inputs, targets = utils.to_device(batch, device)
        outputs = model(inputs)
        metrics = utils.compute_loss(criterion, outputs, targets)
        if evaluate is not None:
            metrics = {**metrics, **evaluate(outputs, targets)}

        n = utils.batch_size(targets)
        count += n
        for key, value in metrics.items():
            totals[key] += value * n

        if writer and visualize and i == 0:
            visualize(writer, inputs, outputs, targets, step)

    return utils.aggregate(totals, count)


@hydra.main(version_base=None, config_path="config", config_name="mnist")
def main(cfg: DictConfig):
    device, rank, world = utils.setup(cfg)
    t, e = cfg.train, cfg.eval
    accum = t.accumulation_steps

    train_loader = instantiate(cfg.data.train)
    val_loader = instantiate(cfg.data.val)
    raw_model = instantiate(cfg.model).to(device)
    criterion = instantiate(t.criterion).to(device)
    evaluate = instantiate(e.metrics)
    visualize = instantiate(e.visualize)

    checkpoints = utils.Checkpoints(cfg, rank)
    utils.initialize_model(raw_model, cfg, checkpoints.resume_path)
    optimizer = utils.build_optimizer(raw_model, t)
    scheduler = utils.build_scheduler(optimizer, t)
    dtype, amp, scaler = utils.setup_precision(t.precision, device)

    # Keep an unwrapped model so checkpoints are portable across launch modes.
    model = torch.compile(raw_model) if t.compile else raw_model
    if world > 1:
        ids = [device.index] if device.type == "cuda" else None
        model = DDP(model, device_ids=ids, **t.ddp)

    ema = None
    if t.ema_decay is not None:
        ema = AveragedModel(raw_model, multi_avg_fn=get_ema_multi_avg_fn(t.ema_decay))

    step, seen = checkpoints.resume(
        model=raw_model, optimizer=optimizer, scheduler=scheduler, scaler=scaler, ema=ema
    )
    batches = utils.infinite_loader(train_loader, seen)
    logger = utils.Logger(cfg, rank, step)
    if rank == 0:
        utils.print_summary(cfg, raw_model, train_loader, device, world, step)

    def run_validation():
        net = ema.module if ema is not None else raw_model
        results = validate(
            net, val_loader, criterion, evaluate, visualize,
            e, device, logger.writer, step,
        )
        logger.log(results, step, "val")
        return results

    if e.at_start:
        checkpoints.update(step, seen, run_validation(), periodic=False)

    while step < t.iterations:
        model.train()
        for name in t.freeze:
            raw_model.get_submodule(name).eval()

        optimizer.zero_grad(set_to_none=True)
        metrics = defaultdict(float)

        for micro in range(accum):
            inputs, targets = utils.to_device(next(batches), device)
            seen += 1

            # Synchronize gradients only on the last microbatch.
            defer_sync = world > 1 and micro < accum - 1
            with model.no_sync() if defer_sync else nullcontext():
                with torch.autocast(device.type, dtype=dtype, enabled=amp):
                    outputs = model(inputs)
                    losses = utils.compute_loss(criterion, outputs, targets)
                    loss = losses["loss"] / accum
                scaler.scale(loss).backward()

            for key, value in losses.items():
                metrics[key] += torch.as_tensor(value, device=device).detach() / accum

        utils.check_finite(metrics["loss"], step)
        scaler.unscale_(optimizer)
        metrics["grad_norm"] = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            t.grad_clip if t.grad_clip is not None else float("inf"),
            error_if_nonfinite=not scaler.is_enabled(),
        )

        metrics["lr"] = optimizer.param_groups[0]["lr"]
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()

        # An FP16 overflow consumes data but skips the optimizer update.
        if scaler.get_scale() < scale:
            continue

        if scheduler is not None:
            scheduler.step()
        if ema is not None:
            ema.update_parameters(raw_model)

        step += 1
        logger.update(metrics, step)

        final = step == t.iterations
        validating = final or (e.every and step % e.every == 0)
        periodic = final or step % t.checkpoint.every == 0
        if periodic or validating:
            results = run_validation() if validating else None
            checkpoints.update(step, seen, results, periodic)

    logger.close()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
