"""Offline tests using synthetic tensors, local files and an in-memory object store."""
import contextlib
import hashlib
import base64
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import family
import reggie
import storage
import tune


class MemoryStore:
    def __init__(self):
        self.files = {}

    def put_object(self, Bucket, Key, Body, IfNoneMatch, ChecksumSHA256):
        if IfNoneMatch != "*" or (Bucket, Key) in self.files:
            raise FileExistsError(Key)
        data = Body.read()
        checksum = base64.b64encode(hashlib.sha256(data).digest()).decode()
        if checksum != ChecksumSHA256:
            raise ValueError("Checksum mismatch")
        self.files[Bucket, Key] = data
        return {"ChecksumSHA256": checksum}

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.files[Bucket, Key])}


class Preview(unittest.TestCase):
    def test_cli_resolves_to_worker(self):
        self.assertEqual(Path(reggie.__file__).resolve(), Path(__file__).resolve().with_name("reggie.py"))

    def setUp(self):
        torch.set_num_threads(1)
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.dev = [([1, 11, 7, 2], 2)]
        self.data = dict(train=[([1, 9, 3, 2], 2), ([1, 10, 5, 4, 2], 2)], dev=self.dev)
        self.args = SimpleNamespace(output=self.root / "run", sha256="a"*64, layers=1, lr=5e-6,
                                    batch=1, seed=42, dev_count=1, steps=2, minutes=2,
                                    resume=None, save_every=1)

    def model(self):
        torch.manual_seed(5)
        # Small synthetic unit-test fixture. The CLI only accepts the two complete profiles.
        return family.Family(dict(width=256, depth=2, heads=8, ff=128, context=64, vocabulary=32))

    def test_device_check_and_cuda_requirement(self):
        report = reggie.run(reggie.options(["doctor", "--device", "cpu"]))
        self.assertTrue(report["attention_backward"])
        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "CUDA"):
                reggie.run(reggie.options(["doctor"]))

    def test_profile_layout_and_vocabulary(self):
        family.vocab_check()
        for tier, (_, n) in family.PROFILES.items():
            with torch.device("meta"):
                m = family.Family(family.architecture(tier))
            self.assertEqual(sum(v.numel() for v in m.parameters()), n)
            self.assertEqual(m.wte.embedding_dim // 256, 4)
        with self.assertRaises(ValueError):
            family.architecture("other")

    def test_masks_and_padding(self):
        x, y = tune.batch(self.data["train"], "cpu")
        self.assertEqual(x.tolist(), [[1, 9, 3, 0], [1, 10, 5, 4]])
        self.assertEqual(y.tolist(), [[-100, 3, 2, -100], [-100, 5, 4, 2]])

    def test_dataset_integrity(self):
        f = self.root / "sample.jsonl"
        f.write_text(json.dumps({"question": "Who?", "answer": "Pat"}))
        seen = set()
        family.dataset(f, seen)
        for record in ({"question": " WHO? ", "answer": "Alex"},
                       {"question": "3" * 2000, "answer": "A"},
                       {"question": "Else", "answer": " ", "notes": "unused"}):
            f.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                family.dataset(f, seen)
        with self.assertRaisesRegex(ValueError, "digest"):
            family.open_job(f, "a"*64)

    def test_resume_and_restore(self):
        m = self.model()
        frozen = m.wte.weight.clone()
        snapshots = []
        with contextlib.redirect_stdout(io.StringIO()):
            tune.train(m, self.data, self.args, "cpu", snapshots.append)
            self.assertTrue(torch.equal(m.wte.weight, frozen))
            self.assertEqual(len(snapshots), 2)
            self.args.output = self.root / "again"
            self.args.resume = snapshots[0]
            other = self.model()
            tune.train(other, self.data, self.args, "cpu")
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(m.parameters(), other.parameters())))
        with self.assertRaisesRegex(ValueError, "Wrong result"):
            tune.restore(snapshots[1], self.model(), "b"*64)
        self.args.output = self.root / "mismatch"
        self.args.lr *= 2
        with self.assertRaisesRegex(ValueError, "recipe"):
            tune.train(self.model(), self.data, self.args, "cpu")
        (snapshots[0] / "state.pt").write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "digest"):
            tune.restore(snapshots[0], self.model(), "a"*64)

    def test_pause_preserves_step(self):
        def pause(path):
            (self.args.output / "PAUSE").touch()
        with contextlib.redirect_stdout(io.StringIO()):
            result = tune.train(self.model(), self.data, self.args, "cpu", pause)
        self.assertEqual((result["step"], result["reason"]), (1, "paused"))
        self.assertIsNone(result["final"])
        with self.assertRaisesRegex(ValueError, "new output"):
            tune.train(self.model(), self.data, self.args, "cpu")

    def test_time_limit(self):
        with patch.object(tune.time, "monotonic", side_effect=[0, 124, 125]), \
                patch.object(tune, "evaluate", return_value={}), contextlib.redirect_stdout(io.StringIO()):
            result = tune.train(self.model(), self.data, self.args, "cpu")
        self.assertEqual((result["step"], result["reason"]), (0, "time"))

    def test_s3_round_trip(self):
        s3 = MemoryStore()
        path = self.root / "step-000000003"
        path.mkdir()
        (path / "state.pt").write_bytes(b"checkpoint")
        (path / "receipt.json").write_text(json.dumps({"sha256": family.digest(path / "state.pt")}))
        dest = "s3://example-bucket/run01"
        with contextlib.redirect_stdout(io.StringIO()):
            storage.backup(s3, dest, path)
        self.assertEqual([key.split("/")[-1] for _, key in s3.files], ["state.pt", "receipt.json"])
        with self.assertRaises(FileExistsError):
            storage.backup(s3, dest, path)
        proof = family.digest(path / "receipt.json")
        url = dest + "/" + path.name
        storage.recover(s3, url, self.root / "copy", proof)
        self.assertEqual((self.root / "copy/state.pt").read_bytes(), b"checkpoint")
        s3.files["example-bucket", "run01/" + path.name + "/state.pt"] = b"bad"
        with self.assertRaisesRegex(ValueError, "digest"):
            storage.recover(s3, url, self.root / "corrupt", proof)
        self.assertFalse((self.root / "corrupt").exists())

    def test_bad_destinations_and_arguments(self):
        for url in ("https://bucket/name", "s3://example", "s3://example/../path", "s3://example/key?x=1"):
            with self.assertRaises(ValueError):
                storage.destination(url)
        with self.assertRaises(ValueError):
            reggie.options("train --job a --sha256 b --output c --minutes nan --steps 4".split())


if __name__ == "__main__":
    unittest.main()
