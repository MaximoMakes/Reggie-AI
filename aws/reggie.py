"""Reggie single-GPU training preview for an existing EC2 instance."""
import argparse
import json
from pathlib import Path
import sys

import torch

from family import open_job, pack, require, vocab_check
from tune import answer, evaluate, restore, train


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("doctor", help="Check the chosen device without a checkpoint or AWS calls")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p = sub.add_parser("pack", help="Build a private job from a verified snapshot and two JSONL files")
    for key in ("checkpoint", "train", "dev", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    for command in ("check", "train", "evaluate", "answer"):
        p = sub.add_parser(command)
        p.add_argument("--job", type=Path, required=True)
        p.add_argument("--sha256", type=str.lower, required=True)
        p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        if command != "train":
            p.add_argument("--result", type=Path, help="Saved step directory")
        if command == "answer":
            p.add_argument("--question", required=True)
            p.add_argument("--limit", type=int, default=64)
        if command in ("train", "evaluate"):
            p.add_argument("--dev-count", type=int, default=8)
        if command == "train":
            p.add_argument("--output", type=Path, required=True)
            p.add_argument("--resume", type=Path)
            p.add_argument("--s3-output", help="Opt in to private s3://bucket/new-prefix checkpoint backups")
            p.add_argument("--steps", type=int, required=True, help="Absolute step target")
            p.add_argument("--minutes", type=float, required=True, help="Per-invocation soft time limit")
            p.add_argument("--save-every", type=int, default=100)
            p.add_argument("--layers", type=int, default=1)
            p.add_argument("--batch", type=int, default=1)
            p.add_argument("--lr", type=float, default=5e-6)
            p.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)
    if args.command == "train":
        require(0 < args.minutes <= 1440 and args.steps > 0 and args.save_every > 0
                and 0 < args.lr <= .01 and 1 <= args.batch <= 128 and 1 <= args.layers <= 4,
                "Invalid time, step, save, rate, batch or layer settings")
    if hasattr(args, "dev_count"):
        require(args.dev_count > 0, "Specify a positive development count")
    if args.command == "answer":
        require(args.question.strip() and 1 <= args.limit <= 1024, "Invalid question or limit")
    return args


def run(args):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.command == "pack":
        return pack(args.checkpoint, args.train, args.dev, args.out)
    device = args.device
    if device == "cuda":
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
                "CUDA with BF16 required. Select --device cpu explicitly for a local check")
    if args.command == "doctor":
        vocab_check()
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        q = torch.ones(1, 2, 8, 32, device=device, dtype=dtype, requires_grad=True)
        y = torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
        y.float().sum().backward()
        require(bool(torch.isfinite(q.grad).all()) and bool((q.grad != 0).any()),
                "Attention backward check failed")
        info = dict(device=device, torch=str(torch.__version__), dtype=str(dtype),
                    attention_backward=True, vocab=2048)
        if device == "cuda":
            info.update(name=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                        free_gib=round(torch.cuda.mem_get_info()[0]/2**30, 2))
        return info
    model, data = open_job(args.job, args.sha256)
    model.to(device)
    if args.command == "train":
        publish = None
        if args.s3_output:
            from storage import backup, client, destination
            destination(args.s3_output)
            storage = client()

            def publish(path):
                backup(storage, args.s3_output, path)
        train(model, data, args, device, publish)
        return
    receipt = restore(args.result, model, args.sha256) if args.result else None
    if args.command == "check":
        return dict(origin=data["origin"], device=torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
                    train=len(data["train"]), dev=len(data["dev"]), step=receipt["step"] if receipt else 0,
                    parameters=data["architecture"]["parameters"])
    if args.command == "evaluate":
        return evaluate(model, data["dev"][:args.dev_count], device)
    return answer(model, args.question, args.limit, device)


if __name__ == "__main__":
    try:
        result = run(options())
        if result is not None:
            print(json.dumps(result, ensure_ascii=True))
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        sys.exit(f"Reggie stopped. {error}")
