"""Opt-in S3 transport. No AWS client is initialized for local commands."""
import argparse
import base64
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import urlsplit

from family import digest, read, require


def destination(uri):
    target = urlsplit(uri)
    folder = target.path.strip("/")
    require(target.scheme == "s3" and re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", target.netloc)
            and not target.query and not target.fragment and folder
            and all(re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", s) for s in folder.split("/")),
            "Use a private s3://bucket/nonempty-prefix with simple names")
    return target.netloc, folder


def client():
    try:
        import boto3
        from botocore.config import Config
    except ImportError:
        raise SystemExit("Install boto3 to use S3")
    return boto3.client("s3", config=Config(connect_timeout=10, read_timeout=90,
                                            retries={"total_max_attempts": 3}))


def upload(s3, bucket, key, path, sha):
    require(path.stat().st_size <= 5_000_000_000, "Single upload limit exceeded")
    checksum = base64.b64encode(bytes.fromhex(sha)).decode()
    with path.open("rb") as body:
        reply = s3.put_object(Bucket=bucket, Key=key, Body=body, IfNoneMatch="*",
                              ChecksumSHA256=checksum)
    require(reply.get("ChecksumSHA256") == checksum, "S3 checksum mismatch")


def backup(s3, uri, generation):
    bucket, folder = destination(uri)
    require(re.fullmatch(r"step-[0-9]+", generation.name), "Choose a step directory")
    prefix = folder + "/" + generation.name + "/"
    receipt = generation / "receipt.json"
    sha = json.loads(read(receipt))["sha256"]
    require(digest(generation / "state.pt") == sha, "Changed checkpoint")
    upload(s3, bucket, prefix + "state.pt", generation / "state.pt", sha)
    # Only a complete transfer publishes the receipt. A partial prefix is never reused.
    proof = digest(receipt)
    upload(s3, bucket, prefix + "receipt.json", receipt, proof)
    print(json.dumps(dict(archived="s3://" + bucket + "/" + prefix, receipt_sha256=proof)), flush=True)


def fetch(s3, bucket, key, target, sha):
    require(re.fullmatch(r"[a-f0-9]{64}", sha) and not target.exists(), "Invalid digest or path in use")
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        tmp = Path(temp) / "download"
        h = hashlib.sha256()
        with closing(s3.get_object(Bucket=bucket, Key=key)["Body"]) as body, tmp.open("xb") as out:
            for block in iter(lambda: body.read(4 << 20), b""):
                h.update(block)
                out.write(block)
        require(h.hexdigest() == sha, "Downloaded file digest mismatch")
        os.link(tmp, target)


def recover(s3, uri, dest, sha):
    bucket, folder = destination(uri)
    require(not dest.exists(), "Choose a fresh result directory")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        path = Path(temp) / "result"
        receipt = path / "receipt.json"
        fetch(s3, bucket, folder + "/receipt.json", receipt, sha)
        fetch(s3, bucket, folder + "/state.pt", path / "state.pt", json.loads(read(receipt))["sha256"])
        path.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fetch-job", "fetch-result", "backup-result"])
    parser.add_argument("uri")
    parser.add_argument("path", type=Path)
    parser.add_argument("--sha256", type=str.lower)
    args = parser.parse_args()
    bucket, key = destination(args.uri)
    if args.action == "backup-result":
        backup(client(), args.uri, args.path)
    else:
        require(args.sha256, "Use the SHA-256 printed by pack or backup")
        if args.action == "fetch-job":
            fetch(client(), bucket, key, args.path, args.sha256)
        else:
            recover(client(), args.uri, args.path, args.sha256)


if __name__ == "__main__":
    main()
