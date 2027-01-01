"""Bounded single-device fine-tuning. A result always needs its original private job."""
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import time
import uuid

import torch
from torch.nn import functional as F

from family import ENGINE, TOK, digest, load, prompt, read, require

VERSION = "reggie-ec2-tail-v1"


def code_id():
    here = Path(__file__).parent
    h = hashlib.sha256()
    for path in (here / "family.py", here / "tune.py", here / "reggie.py",
                 ENGINE / "network.py", ENGINE / "tokenizer.py"):
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def select(model, layers):
    require(1 <= layers <= min(4, len(model.blocks)), "Pick one to four final blocks")
    model.requires_grad_(False)
    for block in model.blocks[-layers:]:
        block.requires_grad_(True)
    model.lnf.requires_grad_(True)
    return {k: v for k, v in model.named_parameters() if v.requires_grad}


def batch(rows, device):
    width = max(len(ids) - 1 for ids, _ in rows)
    x = torch.zeros((len(rows), width), dtype=torch.long)
    y = torch.full_like(x, -100)
    for i, (ids, at) in enumerate(rows):
        tokens = torch.tensor(ids)
        x[i, :len(ids)-1] = tokens[:-1]
        y[i, at-1:len(ids)-1] = tokens[at:]
    return x.to(device), y.to(device)


def mixed(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext()


def objective(model, examples, device):
    x, y = batch(examples, device)
    with mixed(device):
        scores = model(x)
    return F.cross_entropy(scores.flatten(0, 1), y.flatten())


@torch.inference_mode()
def generate(model, ids, limit, device):
    model.eval()
    require(0 < len(ids) <= 1024, "Question exceeds context")
    sequence = list(ids)
    for _ in range(min(limit, 1025 - len(ids))):
        with mixed(device):
            logits = model(torch.tensor([sequence], device=device))[0, -1]
        token = int(logits.argmax())
        if token == TOK.eos_id:
            return sequence[len(ids):], True
        sequence.append(token)
    return sequence[len(ids):], False


def answer(model, question, limit, device):
    ids, ended = generate(model, prompt(question.strip()), limit, device)
    return dict(text=TOK.decode(ids)[0].strip(), ended=ended)


def evaluate(model, rows, device, limit=40):
    # Fixed subset, no examples fed back into training. Never put private text in logs.
    hits = cuts = 0
    for sequence, at in rows:
        output, ended = generate(model, sequence[:at], limit, device)
        hits += int(ended and output == sequence[at:-1])
        cuts += int(not ended)
    return dict(exact=hits, cutoffs=cuts, total=len(rows))


def sync_file(path, value):
    with path.open("xb") as out:
        if isinstance(value, bytes):
            out.write(value)
        else:
            torch.save(value, out)
        out.flush()
        os.fsync(out.fileno())


def restore(directory, model, job_id, expected=None, optimizer=None):
    receipt = json.loads(read(directory / "receipt.json"))
    path = directory / "state.pt"
    require(digest(path) == receipt["sha256"], "Result digest mismatch")
    state = load(path)
    recipe = state["recipe"]
    require(recipe["format"] == VERSION and recipe["job"] == job_id
            and recipe["code"] == code_id() and recipe == receipt["recipe"]
            and state["step"] == receipt["step"] and state["scored"] == receipt["scored"]
            and type(state["step"]) is int and state["step"] > 0, "Wrong result or job")
    if expected is not None:
        require(recipe == expected, "Resume requires the original recipe and device")
    params = select(model, recipe["layers"])
    require(params.keys() == state["delta"].keys(), "Different updated layers")
    with torch.no_grad():
        for key, p in params.items():
            value = state["delta"][key]
            require(value.shape == p.shape and value.dtype == p.dtype
                    and bool(torch.isfinite(value).all()), "Invalid updated weight")
            p.copy_(value)
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
    return receipt


def save(root, params, optimizer, recipe, step, scored, reason, baseline):
    generation = root / f"step-{step:09d}"
    require(not generation.exists(), "Existing generation. Use a fresh output directory")
    require(shutil.disk_usage(root).free > sum(p.numel() for p in params.values()) * 14 + (256 << 20),
            "Insufficient free disk for checkpoint")
    scratch = root / (".writing-" + uuid.uuid4().hex)
    scratch.mkdir()
    state = dict(recipe=recipe, step=step, scored=scored,
                 delta={k: v.detach().cpu() for k, v in params.items()},
                 optimizer=optimizer.state_dict())
    binary = scratch / "state.pt"
    sync_file(binary, state)
    check = load(binary)
    require(check["recipe"] == recipe and check["step"] == step and
            all(torch.equal(v, check["delta"][k]) and bool(torch.isfinite(v).all())
                for k, v in state["delta"].items()), "Checkpoint verification failed")
    del check
    receipt = dict(sha256=digest(binary), recipe=recipe, step=step, scored=scored,
                   reason=reason, baseline=baseline)
    sync_file(scratch / "receipt.json", json.dumps(receipt, sort_keys=True).encode())
    scratch.rename(generation)
    print(json.dumps(dict(saved=generation.name, **receipt)), flush=True)
    return generation


def train(model, data, args, device, publish=None):
    # Resume in a new output folder. The source generation is immutable.
    root = args.output
    require(not root.exists(), "Use a new output directory for each invocation")
    recipe = dict(format=VERSION, code=code_id(), job=args.sha256, layers=args.layers,
                  lr=args.lr, batch=args.batch, seed=args.seed, device=device,
                  torch=str(torch.__version__), dev_count=args.dev_count)
    params = select(model, args.layers)
    optimizer = torch.optim.AdamW(list(params.values()), lr=args.lr, foreach=False)
    step = scored = 0
    baseline = None
    if args.resume:
        old = restore(args.resume, model, args.sha256, recipe, optimizer)
        step, scored, baseline = old["step"], old["scored"], old["baseline"]
    require(step < args.steps, "Steps is an absolute target. Increase it to continue")
    # All immutable saves are retained. Check the maximum possible disk requirement up front.
    intervals = (args.steps - 1) // args.save_every - step // args.save_every
    estimate = (intervals + 1) * (sum(p.numel() for p in params.values()) * 12 + (4 << 20))
    parent = next((p for p in root.absolute().parents if p.exists()), Path.cwd())
    require(shutil.disk_usage(parent).free > estimate + (256 << 20),
            f"Allow at least {estimate/2**30 + .25:.2f} GiB or increase --save-every")
    train_rows = data["train"]
    require(args.batch <= len(train_rows), "Batch exceeds training split")
    dev_rows = data["dev"][:args.dev_count]
    root.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    deadline = start + args.minutes * 60
    request = []

    def interrupt(signum, frame):
        request.append("signal")

    previous = {s: signal.signal(s, interrupt) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        if baseline is None:
            baseline = evaluate(model, dev_rows, device)
        print(json.dumps(dict(baseline=baseline, start=step, target=args.steps,
                              trainable=sum(p.numel() for p in params.values()))), flush=True)
        model.train()
        generation = None
        saved = step
        epoch = -1
        initial = scored
        reason = "target"
        while step < args.steps:
            if request or (root / "PAUSE").exists() or time.monotonic() >= deadline:
                reason = "paused" if request or (root / "PAUSE").exists() else "time"
                break
            examples = []
            for offset in range(step * args.batch, (step + 1) * args.batch):
                turn, index = divmod(offset, len(train_rows))
                if turn != epoch:
                    epoch = turn
                    order = list(range(len(train_rows)))
                    random.Random(args.seed + epoch).shuffle(order)
                examples.append(train_rows[order[index]])
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model, examples, device)
            value = float(loss.detach())
            require(math.isfinite(value), "Non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            scored += sum(len(ids) - at for ids, at in examples)
            if step == 1 or step % 10 == 0 or step == args.steps:
                elapsed = time.monotonic() - start
                print(json.dumps(dict(step=step, loss=value, scored=scored,
                                      targets_per_second=round((scored-initial)/max(.001, elapsed), 2))),
                      flush=True)
            if step % args.save_every == 0 and step != args.steps:
                generation = save(root, params, optimizer, recipe, step, scored, "interval", baseline)
                saved = step
                if publish:
                    publish(generation)
        if step != saved:
            generation = save(root, params, optimizer, recipe, step, scored, reason, baseline)
            if publish:
                publish(generation)
        final = evaluate(model, dev_rows, device) if reason == "target" and not request else None
        summary = dict(reason=reason, step=step, scored=scored, baseline=baseline, final=final,
                       generation=generation.name if generation else None,
                       elapsed_seconds=round(time.monotonic() - start, 2))
        sync_file(root / "summary.json", json.dumps(summary, sort_keys=True).encode())
        print(json.dumps(summary), flush=True)
        return summary
    finally:
        for s, old in previous.items():
            signal.signal(s, old)
