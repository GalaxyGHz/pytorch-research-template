import operator
import os
import random
import shutil
import time
from collections import defaultdict
from fnmatch import fnmatchcase
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.optim.lr_scheduler import LinearLR, SequentialLR


OmegaConf.register_new_resolver("sub", operator.sub, replace=True)


def setup(cfg):
    t = cfg.train
    if t.iterations < 1 or t.accumulation_steps < 1:
        raise ValueError("Iterations and accumulation steps must be positive")
    if not 0 <= t.warmup_steps < t.iterations:
        raise ValueError("Warmup must be shorter than training")
    if t.checkpoint.mode not in ("min", "max") or t.checkpoint.keep_last_n < 0:
        raise ValueError("Use min or max and a nonnegative checkpoint retention count")
    if t.logging.every < 1 or t.checkpoint.every < 1:
        raise ValueError("Logging and checkpoint intervals must be positive")

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(local_rank)
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo")

    rank = dist.get_rank() if world > 1 else 0
    device = torch.device(f"cuda:{local_rank}" if cuda else "cpu")
    seed = cfg.seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return device, rank, world


def setup_precision(precision, device):
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    amp = device.type == "cuda" and dtype != torch.float32
    if amp and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 is unavailable on this GPU")
    scaler = torch.amp.GradScaler("cuda", enabled=amp and dtype == torch.float16)
    return dtype, amp, scaler


def initialize_model(model, cfg, resume_path):
    if cfg.paths.pretrained and not resume_path:
        weights = torch.load(cfg.paths.pretrained, map_location="cpu", weights_only=True)
        result = model.load_state_dict(
            weights.get("model", weights), strict=cfg.train.strict_loading
        )
        if not dist.is_initialized() or dist.get_rank() == 0:
            print(f"Pretrained weights: {result}")

    for name in cfg.train.freeze:
        model.get_submodule(name).requires_grad_(False)


def print_summary(cfg, model, loader, device, world, step):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    batch = getattr(loader, "batch_size", None)
    accum = cfg.train.accumulation_steps
    precision = cfg.train.precision if device.type == "cuda" else "fp32"
    print(f"{cfg.name} | {type(model).__name__} | {trainable:,}/{total:,} trainable parameters")
    print(f"{device} | {precision} | {world} processes | {step:,}/{cfg.train.iterations:,} updates")
    if batch:
        print(f"Effective batch: {batch} x {world} x {accum} = {batch * world * accum}")
    print(f"Output: {cfg.paths.output}", flush=True)


def gather(value):
    if not dist.is_initialized():
        return [value]
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return values


def aggregate(metrics, count):
    """Combine sums and counts even when a validation shard is empty."""
    local = {k: float(v) for k, v in metrics.items()}
    totals = defaultdict(float)
    samples = 0
    for values, n in gather((local, count)):
        samples += n
        for key, value in values.items():
            totals[key] += value
    if not samples:
        raise ValueError("No samples to evaluate")
    return {k: v / samples for k, v in totals.items()}


def sync_buffers(model):
    if dist.is_initialized():
        for buffer in model.buffers():
            dist.broadcast(buffer, src=0)


def check_finite(loss, step):
    finite = torch.isfinite(loss).int()
    if dist.is_initialized():
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    if not finite.item():
        raise FloatingPointError(f"Nonfinite loss after {step} updates")


def to_device(x, device):
    if torch.is_tensor(x):
        return x.to(device, non_blocking=True)
    if isinstance(x, dict):
        return {k: to_device(v, device) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return type(x)(to_device(v, device) for v in x)
    return x


def batch_size(x):
    if torch.is_tensor(x):
        return x.shape[0]
    if isinstance(x, dict):
        return batch_size(next(iter(x.values())))
    return batch_size(x[0])


def infinite_loader(loader, start=0):
    """Resume by consumed microbatches, including any skipped FP16 updates."""
    if len(loader) == 0:
        raise ValueError("Training dataloader is empty")
    epoch, offset = divmod(start, len(loader))
    while True:
        if hasattr(loader.sampler, "set_epoch"):
            loader.sampler.set_epoch(epoch)
        yield from islice(loader, offset, None)
        epoch += 1
        offset = 0


def compute_loss(criterion, outputs, targets):
    losses = criterion(outputs, targets)
    return losses if isinstance(losses, dict) else {"loss": losses}


def build_optimizer(model, cfg):
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    groups = []
    for group in cfg.param_groups:
        options = OmegaConf.to_container(group, resolve=True)
        pattern = options.pop("pattern")
        names = [name for name in params if fnmatchcase(name, pattern)]
        if not names:
            raise ValueError(f"No remaining trainable parameters match {pattern}")
        groups.append({"params": [params.pop(k) for k in names], **options})

    if params:
        groups.append({"params": list(params.values())})

    factory = instantiate(cfg.optimizer, _partial_=True, _convert_="all")
    return factory(groups)


def build_scheduler(optimizer, cfg):
    factory = instantiate(cfg.scheduler, _partial_=True)
    scheduler = factory(optimizer) if factory else None
    if not cfg.warmup_steps:
        return scheduler

    warmup = LinearLR(
        optimizer, start_factor=cfg.warmup_start_factor, total_iters=cfg.warmup_steps
    )
    if scheduler is None:
        return warmup
    return SequentialLR(optimizer, [warmup, scheduler], milestones=[cfg.warmup_steps])


def get_rng_state():
    # Store NumPy's array as a list so weights_only=True can restore the checkpoint.
    name, keys, pos, gaussian, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), pos, gaussian, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }


def set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"])


def link_checkpoint(source, target):
    """Keep immutable snapshots without duplicating weights on supported filesystems."""
    tmp = target.with_suffix(".link.tmp")
    tmp.unlink(missing_ok=True)
    try:
        os.link(source, tmp)
    except OSError:
        shutil.copyfile(source, tmp)
    tmp.replace(target)


class Checkpoints:
    def __init__(self, cfg, rank):
        self.cfg = cfg.train.checkpoint
        self.rank = rank
        self.folder = Path(cfg.paths.output) / "checkpoints"
        self.last = self.folder / "last.pt"
        self.best = float("inf") if self.cfg.mode == "min" else float("-inf")
        self.resume_path = cfg.paths.resume
        if self.resume_path == "auto":
            self.resume_path = self.last if self.last.exists() else None

        if rank == 0:
            self.folder.mkdir(parents=True, exist_ok=True)
            filename = "resume_config.yaml" if self.resume_path else "config.yaml"
            OmegaConf.save(cfg, self.folder.parent / filename, resolve=True)

    def resume(self, **objects):
        self.objects = {k: v for k, v in objects.items() if v is not None}
        if not self.resume_path:
            return 0, 0

        state = torch.load(self.resume_path, map_location="cpu", weights_only=True)
        for name, obj in self.objects.items():
            obj.load_state_dict(state[name])

        if self.rank < len(state["rng"]):
            set_rng_state(state["rng"][self.rank])
        if state["monitor"] == (self.cfg.monitor, self.cfg.mode):
            self.best = state["best"]
        if self.rank == 0:
            print(f"Resuming from {self.resume_path}")
        return state["step"], state["seen"]

    def update(self, step, seen, metrics, periodic):
        improved = False
        if metrics is not None and self.cfg.save_best:
            score = metrics[self.cfg.monitor]
            improved = score < self.best if self.cfg.mode == "min" else score > self.best
            if improved:
                self.best = score

        if not periodic and not improved:
            return

        rng = gather(get_rng_state())
        if self.rank == 0:
            state = {k: v.state_dict() for k, v in self.objects.items()}
            state.update(step=step, seen=seen, best=self.best, rng=rng,
                         monitor=(self.cfg.monitor, self.cfg.mode))

            # Replace the file atomically so existing hard links retain their contents.
            tmp = self.last.with_suffix(".tmp")
            torch.save(state, tmp)
            tmp.replace(self.last)

            if improved:
                link_checkpoint(self.last, self.folder / "best.pt")
                print(f"New best validation {self.cfg.monitor}: {self.best:.6g}")
            if periodic and self.cfg.keep_last_n:
                link_checkpoint(self.last, self.folder / f"step_{step:09d}.pt")
                files = sorted(self.folder.glob("step_*.pt"), reverse=True)
                for path in files[self.cfg.keep_last_n:]:
                    path.unlink()

        if dist.is_initialized():
            dist.barrier()


class Logger:
    def __init__(self, cfg, rank, step):
        self.rank = rank
        self.every = cfg.train.logging.every
        self.iterations = cfg.train.iterations
        self.running = defaultdict(float)
        self.count = 0
        self.writer = None
        if rank == 0 and cfg.train.logging.tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(
                Path(cfg.paths.output) / "tensorboard", purge_step=step + 1
            )
        self.start = time.perf_counter()

    def log(self, metrics, step, prefix):
        if self.rank != 0:
            return
        values = " | ".join(f"{k}: {v:.5g}" for k, v in metrics.items())
        print(f"[{step:07d}/{self.iterations}] {prefix} | {values}", flush=True)
        if self.writer:
            for key, value in metrics.items():
                self.writer.add_scalar(f"{prefix}/{key}", value, step)

    def update(self, metrics, step):
        for key, value in metrics.items():
            if key != "lr":
                self.running[key] += value
        self.count += 1
        if step % self.every and step != self.iterations:
            return

        stats = aggregate(self.running, self.count)
        elapsed = time.perf_counter() - self.start
        stats["lr"] = metrics["lr"]
        stats["it/s"] = self.count / elapsed
        stats["eta_min"] = (self.iterations - step) / stats["it/s"] / 60
        if torch.cuda.is_available():
            stats["memory_gb"] = torch.cuda.max_memory_allocated() / 1e9

        self.log(stats, step, "train")
        self.running.clear()
        self.count = 0
        self.start = time.perf_counter()

    def close(self):
        if self.writer:
            self.writer.close()
