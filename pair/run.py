"""Train a baseline or PAIR and evaluate the best EMA checkpoint."""

import argparse
import copy
import json
import math
import os
from pathlib import Path

import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset

from .data import CANDIDATES, EPOCHS, Windows, generate_demo
from .metrics import loss, rollout
from .model import UNet


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def lr_at(task, index, epochs):
    if task == "demo" or epochs <= 10:
        return 5e-5
    if index < 10:
        return 5e-5 * (index + int(task == "acoustic")) / 10
    return 2.5e-5 * (1 + math.cos(math.pi * (index - 10) / (epochs - 10)))


def candidate(task, epoch, epochs):
    if task == "ns" and epochs == 1000:
        return epoch > 1 and (epoch - 1) % 5 == 0
    return epoch == epochs or epoch in CANDIDATES.get(task, [])


def scores(model, args, split, device, rank, world):
    data = Windows(args.task, args.data, split)
    ds = Subset(data, range(rank, len(data), world))
    # Keep large rollout windows out of worker shared memory.
    batch = (
        args.batch_size if args.task == "ns" and split == "valid" else args.eval_batch
    )
    loader = DataLoader(ds, batch_size=batch, num_workers=0)
    totals = torch.zeros(data.steps, device=device, dtype=torch.float64)
    model.eval()
    for x, y in loader:
        amp = args.task == "ns" and split == "valid" and device.type == "cuda"
        with torch.autocast(device_type=device.type, enabled=amp):
            values = rollout(
                model,
                args.task,
                x.to(device),
                y.to(device),
                validation=split == "valid",
            )
        totals += values.double().sum(0)
    data.close()
    if world > 1:
        dist.all_reduce(totals)
    if not torch.isfinite(totals).all():
        raise ValueError(f"Non-finite {split} errors")
    return (totals / len(data)).cpu()


def train(model, args, device, rank, world, config):
    ds = Windows(args.task, args.data, "train")
    if args.batch_size % world or args.batch_size > len(ds):
        raise ValueError("Global batch must divide across ranks and fit training set")
    sampler = DistributedSampler(
        ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size // world,
        sampler=sampler,
        drop_last=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    net = (
        DistributedDataParallel(
            model, device_ids=[device.index] if device.type == "cuda" else None
        )
        if world > 1
        else model
    )
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    opt = torch.optim.AdamW(
        model.parameters(), lr=5e-5, betas=(0.99, 0.999), weight_decay=0.03
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start = 0
    best = math.inf
    last = args.out / "last.pt"
    if args.resume:
        ck = torch.load(last, map_location="cpu", weights_only=True)
        if ck["config"] != config:
            raise ValueError("Resume with original run settings")
        model.load_state_dict(ck["raw"])
        ema.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start, best = ck["epoch"], ck["best"]
    elif last.exists() or (args.out / "best.pt").exists():
        raise FileExistsError("Choose a new --out or use --resume")
    for i in range(start, args.epochs):
        sampler.set_epoch(i)
        torch.manual_seed(args.seed + rank + world * (i + 1))
        net.train()
        total = torch.zeros((), device=device)
        for group in opt.param_groups:
            group["lr"] = lr_at(args.task, i, args.epochs)
        for x, y in loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
                pred = net(x.to(device, non_blocking=True))
                objective = loss(args.task, pred, y[:, 0].to(device, non_blocking=True))
            scaler.scale(objective).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                with torch.no_grad():
                    for a, b in zip(ema.parameters(), model.parameters()):
                        a.lerp_(b, 1 - 0.9995)
            total += objective.detach()
        if world > 1:
            dist.all_reduce(total)
        if not torch.isfinite(total):
            raise FloatingPointError("Non-finite training loss")
        epoch = i + 1
        log = {
            "epoch": epoch,
            "loss": total.item() / (len(loader) * world),
            "lr": opt.param_groups[0]["lr"],
        }
        state = {"config": config, "model": ema.state_dict(), "epoch": epoch}
        if candidate(args.task, epoch, args.epochs):
            score = scores(ema, args, "valid", device, rank, world).mean().item()
            log["validation"] = score
            if score < best:
                best = score
                if rank == 0:
                    save(dict(state, best=best), args.out / "best.pt")
        if rank == 0:
            print(json.dumps(log), flush=True)
            with (args.out / "train.jsonl").open("a") as f:
                f.write(json.dumps(log) + "\n")
            save(
                dict(
                    state,
                    best=best,
                    raw=model.state_dict(),
                    optimizer=opt.state_dict(),
                    scaler=scaler.state_dict(),
                ),
                last,
            )
    ds.close()
    if world > 1:
        dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=EPOCHS)
    parser.add_argument("--model", choices=["unet", "pair"], default="pair")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--eval-batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    demo = args.task == "demo"
    if args.epochs is None:
        args.epochs = EPOCHS[args.task]
    if args.batch_size is None:
        args.batch_size = 2 if demo else 32
    if min(args.batch_size, args.eval_batch, args.epochs) < 1:
        parser.error("Epochs and batch sizes must be positive")
    args.out = args.out or Path("runs") / args.task / args.model / str(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    args.data = args.data or (
        args.out / "demo.h5"
        if demo
        else Path("data") / ("rd.h5" if args.task == "rd" else args.task)
    )
    rank = int(os.getenv("RANK", "0"))
    world = int(os.getenv("WORLD_SIZE", "1"))
    cuda = args.device == "cuda"
    if cuda:
        torch.cuda.set_device(int(os.getenv("LOCAL_RANK", "0")))
    else:
        torch.set_num_threads(min(4, torch.get_num_threads()))
    device = (
        torch.device("cuda", torch.cuda.current_device())
        if cuda
        else torch.device("cpu")
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo")
    try:
        if rank == 0 and demo and not args.data.exists():
            generate_demo(args.data)
        if world > 1:
            dist.barrier()
        config = {
            k: getattr(args, k)
            for k in ("task", "model", "seed", "epochs", "batch_size")
        }
        config["world_size"] = world
        torch.manual_seed(args.seed)
        model = UNet(
            "ns" if demo else args.task,
            args.model == "pair",
            **({"size": 32, "width": 4} if demo else {}),
        ).to(device)
        if not args.evaluate:
            train(model, args, device, rank, world, config)
        ck = torch.load(args.out / "best.pt", map_location="cpu", weights_only=True)
        for key in ("task", "model", "seed"):
            if ck["config"][key] != config[key]:
                raise ValueError(f"Checkpoint {key} mismatch")
        model.load_state_dict(ck["model"])
        curve = scores(model, args, "test", device, rank, world).tolist()
        if rank == 0:
            endpoint = min(len(curve), 100)
            result = {
                "config": ck["config"],
                "best_epoch": ck["epoch"],
                "steps": len(curve),
                "endpoint_step": endpoint,
                "endpoint": curve[endpoint - 1],
                "curve": curve,
            }
            (args.out / "test.json").write_text(json.dumps(result, indent=2) + "\n")
            print(
                f"Best epoch {ck['epoch']}, step {endpoint} error {curve[endpoint - 1]:.7g}"
            )
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
