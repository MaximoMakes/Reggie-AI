"""Read private FG4 snapshots and prepare self-contained, direct-answer tuning jobs."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import torch
from torch import nn

ENGINE = Path(__file__).resolve().parents[1] / "foundry-asahi" / "engine"
# Foundry has its own reggie.py. Scope the engine path to these imports so
# later CLI imports still resolve to the worker in this directory.
sys.path.insert(0, str(ENGINE))
try:
    from network import ReggieV4Torch
    from tokenizer import load_tokenizer
finally:
    sys.path.pop(0)

VOCAB = ENGINE / "fresh_digit_bpe_2048.json"
VOCAB_ID = "72725ddf921f8848804a5b523218f0acde5c59f6f942c02d27fa8bc42128291a"
TOK = load_tokenizer(VOCAB)
PROFILES = {"midget": (7, 91912577), "manz": (64, 809897345)}
JOB = "reggie-ec2-job-v1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


def read(path):
    return Path(path).read_text(encoding="utf-8-sig")


def vocab_check():
    data = VOCAB.read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(data).hexdigest() == VOCAB_ID, "Tokenizer mismatch")


def architecture(tier):
    require(tier in PROFILES, "Select a Midget or Manz family checkpoint")
    depth, count = PROFILES[tier]
    return dict(model="FG4", variant="FG4-family-1", tier=tier, parameters=count,
                depth=depth, context=1024, width=1024, heads=32, ff=4096,
                vocabulary=2048, read=192, activation="gelu_tanh",
                tied="wte.weight", logit_divisor=4, position="learned", copy="learned-causal")


class Family(ReggieV4Torch):
    """Keep read-head tensors intact. Train the ordinary direct language objective."""

    def __init__(self, arch):
        width = arch["width"]
        super().__init__(arch["vocabulary"], width, arch["depth"], arch["heads"],
                         arch["ff"], arch["context"], 0.0)
        self.read_q = nn.Linear(width, 192)
        self.read_k = nn.Linear(width, 192)
        self.read_prev = nn.Linear(width, 192, bias=False)
        self.gate = nn.Linear(width, 1)

    def forward(self, idx):
        # The released 1024-wide profiles share the desktop logit divisor of four.
        return super().forward(idx).float()


def model_for(arch, state):
    require(architecture(arch["tier"]) == arch, "Unsupported architecture")
    with torch.device("meta"):
        model = Family(arch)
    layout = model.state_dict()
    require(set(state) == set(layout), "Missing or unexpected weights")
    for key, ref in layout.items():
        value = state[key]
        require(value.shape == ref.shape and value.dtype == torch.float32
                and value.layout == torch.strided, "Invalid tensor " + key)
        require(bool(torch.isfinite(value).all()), "Non-finite weights")
    require(sum(t.numel() for t in state.values()) == arch["parameters"], "Size mismatch")
    model.load_state_dict(state, strict=True, assign=True)
    return model


def source(directory):
    vocab_check()
    path = directory / "resume.pt"
    pin = json.loads(read(directory / "resume.json"))
    verified = json.loads(read(directory / "verified.json"))["pin"]
    require(pin == verified and pin["bytes"] == path.stat().st_size
            and pin["sha256"] == digest(path), "Checkpoint receipt mismatch")
    raw = load(path)
    sig = raw["signature"]
    arch = architecture(pin["tier"])
    require(raw["schema"] == "reggie-family-train-v1" and sig["architecture"] == arch
            and sig["tier"] == arch["tier"] and sig["vocab"] == VOCAB_ID
            and pin["parameters"] == arch["parameters"] and raw["counts"] == pin["counts"]
            and raw["step"] == pin["step"] and raw["stream_id"] == pin["stream_id"],
            "Inconsistent family metadata")
    return model_for(arch, raw["model"]), arch, pin


def prompt(text):
    return TOK.encode("User: " + text + "\nReggie:", True, False)


def dataset(path, seen):
    rows = []
    with path.open(encoding="utf-8-sig") as stream:
        for i, line in enumerate(stream, 1):
            obj = json.loads(line)
            require(isinstance(obj, dict) and set(obj) == {"question", "answer"}
                    and all(isinstance(s, str) and s.strip() for s in obj.values()),
                    f"Expected question and answer strings on line {i}")
            question = obj["question"].strip()
            key = " ".join(question.casefold().split())
            require(key not in seen, f"Duplicate question or split overlap on line {i}")
            seen.add(key)
            prefix = prompt(question)
            answer = TOK.encode(" " + obj["answer"].strip(), False, True)
            require(len(prefix) + len(answer) <= 1025, f"Overlong record on line {i}")
            rows.append((prefix + answer, len(prefix)))
    require(rows, "Empty dataset")
    return rows


def pack(directory, train, dev, target):
    require(not target.exists(), "Use a new job path outside your repository")
    seen = set()
    data = dataset(train, seen)
    validation = dataset(dev, seen)
    model, arch, pin = source(directory)
    origin = dict(sha256=pin["sha256"], step=pin["step"], tier=pin["tier"])
    # No file paths, desktop optimizer, RNG or private workspace metadata in the job.
    job = dict(format=JOB, vocab=VOCAB_ID, origin=origin, architecture=arch,
               model=model.state_dict(), train=data, dev=validation)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
        tmp = Path(scratch) / "job.pt"
        with tmp.open("xb") as f:
            torch.save(job, f)
            f.flush()
            os.fsync(f.fileno())
        check = load(tmp)
        require(check["origin"] == origin and check["train"] == data and check["dev"] == validation,
                "Job verification failed")
        require(all(torch.equal(t, check["model"][n]) for n, t in job["model"].items()),
                "Saved job weights differ")
        del check
        sha = digest(tmp)
        os.link(tmp, target)
    return dict(sha256=sha, train=len(data), dev=len(validation), origin=origin)


def open_job(path, sha):
    vocab_check()
    require(digest(path) == sha.lower(), "Job digest mismatch")
    data = load(path)
    require(data["format"] == JOB and data["vocab"] == VOCAB_ID
            and data["origin"]["tier"] == data["architecture"]["tier"], "Incompatible input job")
    seen = set()
    for split in ("train", "dev"):
        require(data[split], "Empty split")
        for ids, at in data[split]:
            require(0 < at < len(ids) <= 1025 and ids[0] == 1 and ids[-1] == 2
                    and all(type(x) is int and 3 <= x < 2048 for x in ids[1:-1]),
                    "Invalid token sequence")
            key = tuple(ids[:at])
            require(key not in seen, "Duplicate tokenized prompt")
            seen.add(key)
    return model_for(data["architecture"], data["model"]), data
