"""Tokenizers for Reggie V4: raw bytes, byte-BPE, and digit-isolated byte-BPE.

All tokenizers preserve exact UTF-8 byte round-trips, punctuation, accents, and
whitespace. BPE merges are fit strictly on training text only.
"""
from __future__ import annotations

import collections
import json
import unicodedata
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
SPECIAL_COUNT = 3
BYTE_OFFSET = SPECIAL_COUNT  # byte b in 0..255 maps to token ID b + 3

BYTE_CLASSES = ("whitespace", "punctuation", "digits", "letters", "rare")


def classify_byte(b: int) -> str:
    """Classify a single UTF-8 byte into one of the five V4 diagnostic classes."""
    if b in (9, 10, 11, 12, 13, 32):  # \t \n \v \f \r space
        return "whitespace"
    if 48 <= b <= 57:  # '0'..'9'
        return "digits"
    if (65 <= b <= 90) or (97 <= b <= 122):  # ASCII letters
        return "letters"
    if 33 <= b <= 126:  # printable ASCII punctuation/symbols
        return "punctuation"
    return "rare"  # control bytes and non-ASCII UTF-8 continuation/lead bytes


def _is_digit_byte(b: int) -> bool:
    return 48 <= b <= 57


def _is_digit_seq(seq: bytes) -> bool:
    return any(_is_digit_byte(b) for b in seq)


class BaseTokenizer:
    name: str = "base"
    vocab_size: int = 259
    pad_id: int = PAD_ID
    bos_id: int = BOS_ID
    eos_id: int = EOS_ID

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = True) -> List[int]:
        raise NotImplementedError

    def decode(self, ids: Sequence[int], stop_at_eos: bool = True) -> Tuple[str, int]:
        """Return (decoded_utf8_text, invalid_utf8_byte_count)."""
        raw = self.decode_bytes(ids, stop_at_eos=stop_at_eos)
        invalid = 0
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            text = raw.decode("utf-8", errors="replace")
            invalid = text.count("\ufffd")
        return text, invalid

    def decode_bytes(self, ids: Sequence[int], stop_at_eos: bool = True) -> bytes:
        raise NotImplementedError

    def token_bytes(self, token_id: int) -> bytes:
        raise NotImplementedError

    def save(self, path: Path) -> None:
        raise NotImplementedError


class RawByteTokenizer(BaseTokenizer):
    """Direct reversible byte tokenizer: vocab = [PAD, BOS, EOS] + 256 byte values."""

    def __init__(self) -> None:
        self.name = "raw_bytes"
        self.vocab_size = SPECIAL_COUNT + 256

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = True) -> List[int]:
        raw = text.encode("utf-8")
        out: List[int] = []
        if add_bos:
            out.append(self.bos_id)
        out.extend(b + BYTE_OFFSET for b in raw)
        if add_eos:
            out.append(self.eos_id)
        return out

    def decode_bytes(self, ids: Sequence[int], stop_at_eos: bool = True) -> bytes:
        out = bytearray()
        for tid in ids:
            t = int(tid)
            if t == self.eos_id:
                if stop_at_eos:
                    break
                continue
            if t in (self.pad_id, self.bos_id):
                continue
            b = t - BYTE_OFFSET
            if 0 <= b <= 255:
                out.append(b)
        return bytes(out)

    def token_bytes(self, token_id: int) -> bytes:
        t = int(token_id)
        if t < BYTE_OFFSET:
            return b""
        return bytes([t - BYTE_OFFSET])

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"type": "raw_bytes", "vocab_size": self.vocab_size}, indent=2), encoding="utf-8")


class ByteBPETokenizer(BaseTokenizer):
    """Reversible byte-level BPE with optional digit isolation."""

    def __init__(
        self,
        merges: List[Tuple[int, int]] | None = None,
        isolate_digits: bool = False,
        target_vocab_size: int = 1024,
    ) -> None:
        self.isolate_digits = bool(isolate_digits)
        self.name = f"digit_isolated_bpe_{target_vocab_size}" if self.isolate_digits else f"byte_bpe_{target_vocab_size}"
        self.target_vocab_size = int(target_vocab_size)
        self.merges: List[Tuple[int, int]] = list(merges or [])
        self._id_to_bytes: List[bytes] = [b"", b"", b""] + [bytes([i]) for i in range(256)]
        self._merge_rank: Dict[Tuple[int, int], int] = {}
        self._merge_to_id: Dict[Tuple[int, int], int] = {}
        self._rebuild_tables()

    def _rebuild_tables(self) -> None:
        self._id_to_bytes = [b"", b"", b""] + [bytes([i]) for i in range(256)]
        self._merge_rank = {}
        self._merge_to_id = {}
        for idx, (a, b) in enumerate(self.merges):
            new_id = len(self._id_to_bytes)
            self._id_to_bytes.append(self._id_to_bytes[a] + self._id_to_bytes[b])
            self._merge_rank[(a, b)] = idx
            self._merge_to_id[(a, b)] = new_id
        self.vocab_size = len(self._id_to_bytes)

    def fit(self, texts: Sequence[str], max_merges: int | None = None) -> None:
        """Train BPE merges strictly on the provided training texts."""
        if max_merges is None:
            max_merges = self.target_vocab_size - (SPECIAL_COUNT + 256)
        if max_merges <= 0:
            self.merges = []
            self._rebuild_tables()
            return

        # Pre-split into whitespace-attached chunks to keep merges fast & readable.
        # Keep every byte verbatim so round-trip is exact.
        chunk_counts: collections.Counter[Tuple[int, ...]] = collections.Counter()
        for t in texts:
            raw = t.encode("utf-8")
            start = 0
            n = len(raw)
            i = 0
            while i < n:
                # Start new chunk at space boundary (leading space attaches to word)
                if i > start and raw[i] in (32, 10, 9):
                    seq = tuple(b + BYTE_OFFSET for b in raw[start:i])
                    chunk_counts[seq] += 1
                    start = i
                i += 1
            if start < n:
                seq = tuple(b + BYTE_OFFSET for b in raw[start:n])
                chunk_counts[seq] += 1

        # Build working list of [token_list, freq]
        vocab_items = [[list(seq), freq] for seq, freq in chunk_counts.items()]
        id_bytes = [b"", b"", b""] + [bytes([i]) for i in range(256)]
        merges: List[Tuple[int, int]] = []

        # Initial pair counts
        pair_counts: collections.Counter[Tuple[int, int]] = collections.Counter()
        for seq, freq in vocab_items:
            for j in range(len(seq) - 1):
                a, b = seq[j], seq[j + 1]
                if self.isolate_digits and (_is_digit_seq(id_bytes[a]) or _is_digit_seq(id_bytes[b])):
                    continue
                pair_counts[(a, b)] += freq

        for _ in range(max_merges):
            if not pair_counts:
                break
            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < 2:
                break
            a, b = best_pair
            new_id = len(id_bytes)
            id_bytes.append(id_bytes[a] + id_bytes[b])
            merges.append(best_pair)
            del pair_counts[best_pair]

            # Apply merge across chunks and update pair counts incrementally
            for item in vocab_items:
                seq, freq = item
                if len(seq) < 2:
                    continue
                # Quick skip if neither token present
                if a not in seq:
                    continue
                new_seq: List[int] = []
                i = 0
                changed = False
                m = len(seq)
                while i < m:
                    if i < m - 1 and seq[i] == a and seq[i + 1] == b:
                        new_seq.append(new_id)
                        i += 2
                        changed = True
                    else:
                        new_seq.append(seq[i])
                        i += 1
                if changed:
                    for j in range(len(seq) - 1):
                        pa, pb = seq[j], seq[j + 1]
                        if (pa, pb) != best_pair:
                            if not (self.isolate_digits and (_is_digit_seq(id_bytes[pa]) or _is_digit_seq(id_bytes[pb]))):
                                pair_counts[(pa, pb)] -= freq
                                if pair_counts[(pa, pb)] <= 0:
                                    del pair_counts[(pa, pb)]
                    for j in range(len(new_seq) - 1):
                        pa, pb = new_seq[j], new_seq[j + 1]
                        if not (self.isolate_digits and (_is_digit_seq(id_bytes[pa]) or _is_digit_seq(id_bytes[pb]))):
                            pair_counts[(pa, pb)] += freq
                    item[0] = new_seq

        self.merges = merges
        self._rebuild_tables()

    def _encode_bytes_no_special(self, raw: bytes) -> List[int]:
        if not raw:
            return []
        ids = [b + BYTE_OFFSET for b in raw]
        if not self._merge_rank or len(ids) < 2:
            return ids
        # Split into whitespace-leading chunks matching training pre-tokenization
        out: List[int] = []
        n = len(ids)
        start = 0
        for i in range(1, n + 1):
            if i == n or raw[i] in (32, 10, 9):
                chunk = ids[start:i]
                while len(chunk) >= 2:
                    best_rank = None
                    best_pair = None
                    for j in range(len(chunk) - 1):
                        pair = (chunk[j], chunk[j + 1])
                        r = self._merge_rank.get(pair)
                        if r is not None and (best_rank is None or r < best_rank):
                            best_rank = r
                            best_pair = pair
                    if best_pair is None:
                        break
                    a, b = best_pair
                    new_id = self._merge_to_id[best_pair]
                    nxt: List[int] = []
                    j = 0
                    m = len(chunk)
                    while j < m:
                        if j < m - 1 and chunk[j] == a and chunk[j + 1] == b:
                            nxt.append(new_id)
                            j += 2
                        else:
                            nxt.append(chunk[j])
                            j += 1
                    chunk = nxt
                out.extend(chunk)
                start = i
        return out

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = True) -> List[int]:
        out: List[int] = []
        if add_bos:
            out.append(self.bos_id)
        out.extend(self._encode_bytes_no_special(text.encode("utf-8")))
        if add_eos:
            out.append(self.eos_id)
        return out

    def decode_bytes(self, ids: Sequence[int], stop_at_eos: bool = True) -> bytes:
        out = bytearray()
        for tid in ids:
            t = int(tid)
            if t == self.eos_id:
                if stop_at_eos:
                    break
                continue
            if t in (self.pad_id, self.bos_id):
                continue
            if 0 <= t < len(self._id_to_bytes):
                out.extend(self._id_to_bytes[t])
        return bytes(out)

    def token_bytes(self, token_id: int) -> bytes:
        t = int(token_id)
        if 0 <= t < len(self._id_to_bytes):
            return self._id_to_bytes[t]
        return b""

    def save(self, path: Path) -> None:
        payload = {
            "type": "byte_bpe",
            "name": self.name,
            "isolate_digits": self.isolate_digits,
            "target_vocab_size": self.target_vocab_size,
            "vocab_size": self.vocab_size,
            "merges": self.merges,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_tokenizer(path: Path) -> BaseTokenizer:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["type"] == "raw_bytes":
        return RawByteTokenizer()
    if data["type"] == "byte_bpe":
        return ByteBPETokenizer(
            merges=[tuple(m) for m in data["merges"]],
            isolate_digits=bool(data.get("isolate_digits", False)),
            target_vocab_size=int(data.get("target_vocab_size", data["vocab_size"])),
        )
    raise ValueError(f"Unknown tokenizer type: {data['type']}")


def tokenizer_diagnostics(tok: BaseTokenizer, samples: Sequence[str]) -> Dict[str, object]:
    """Measure round-trips, compression, unseen-name length, and digit segmentation."""
    exact_roundtrip = 0
    total_bytes = 0
    total_tokens = 0
    for s in samples:
        ids = tok.encode(s, add_bos=False, add_eos=False)
        dec, inv = tok.decode(ids, stop_at_eos=False)
        if dec == s and inv == 0:
            exact_roundtrip += 1
        total_bytes += len(s.encode("utf-8"))
        total_tokens += len(ids)
    unseen_names = ["Krzysztof", "Mekonnen", "Ngozi", "Abernathy", "Wrocław", "Tōkyō"]
    name_lens = {n: len(tok.encode(n, add_bos=False, add_eos=False)) for n in unseen_names}
    num_sample = "1234567890"
    num_ids = tok.encode(num_sample, add_bos=False, add_eos=False)
    return {
        "name": tok.name,
        "vocab_size": tok.vocab_size,
        "roundtrip_ok": exact_roundtrip,
        "roundtrip_total": len(samples),
        "bytes_per_token": round(total_bytes / max(total_tokens, 1), 4),
        "tokens_per_byte": round(total_tokens / max(total_bytes, 1), 4),
        "unseen_name_tokens": name_lens,
        "digit_sample_tokens": len(num_ids),
        "digit_sample_pieces": [tok.token_bytes(i).decode("utf-8", errors="replace") for i in num_ids],
    }
