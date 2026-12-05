"""Memory-safe byte-offset indexed corpora, word cropping, and mixed batch collators."""

import array
import hashlib
import math
import os
import random
import struct
from typing import Dict, List, Optional, Sequence, Tuple

from torch.utils.data import Dataset

from .constants import MAX_SLOTS
from .factorize import collate, encode, encode_prefix_pair, get_pad_id, get_sep_id


class ByteOffsetCorpus:
    """Lazy UTF-8 line reader backed by byte offsets (`array('Q')`, ~8 bytes per line)."""

    def __init__(
        self,
        path: str,
        max_lines: Optional[int] = None,
        cache_idx: bool = True,
    ):
        self.path = os.path.abspath(path)
        if not os.path.isfile(self.path):
            raise FileNotFoundError(f"Corpus file not found: {self.path}")
        self.file_size = os.path.getsize(self.path)
        self.offsets = self._load_or_build_index(cache_idx=cache_idx)
        if max_lines is not None and max_lines > 0:
            self.offsets = self.offsets[:max_lines]
        self._fh = None
        self._pid: Optional[int] = None

    def _idx_candidate_path(self) -> str:
        return self.path + ".qwenfda.idx"

    def _load_or_build_index(self, cache_idx: bool) -> array.array:
        idx_path = self._idx_candidate_path()
        if cache_idx and os.path.isfile(idx_path):
            try:
                with open(idx_path, "rb") as f:
                    hdr = f.read(16)
                    if len(hdr) == 16:
                        sz, count = struct.unpack("<QQ", hdr)
                        if sz == self.file_size:
                            arr = array.array("Q")
                            arr.fromfile(f, count)
                            return arr
            except OSError:
                pass

        arr = array.array("Q")
        with open(self.path, "rb") as f:
            while True:
                pos = f.tell()
                raw = f.readline()
                if not raw:
                    break
                if raw.strip():
                    arr.append(pos)

        if cache_idx:
            try:
                tmp_path = f"{idx_path}.{os.getpid()}.tmp"
                with open(tmp_path, "wb") as f:
                    f.write(struct.pack("<QQ", self.file_size, len(arr)))
                    arr.tofile(f)
                os.replace(tmp_path, idx_path)
            except OSError:
                pass
        return arr

    def __len__(self) -> int:
        return len(self.offsets)

    def _ensure_open(self):
        pid = os.getpid()
        if self._fh is None or self._pid != pid:
            if self._fh is not None:
                try:
                    self._fh.close()
                except OSError:
                    pass
            self._fh = open(self.path, "rb")
            self._pid = pid

    def __getitem__(self, idx: int) -> str:
        self._ensure_open()
        self._fh.seek(self.offsets[idx])
        line = self._fh.readline().decode("utf-8", errors="replace").strip()
        return line

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None
            self._pid = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_fh"] = None
        state["_pid"] = None
        return state


def _crop_to_word_window(text: str, max_words: int, rng: Optional[random.Random] = None) -> str:
    """Fast pre-crop by words so multi-thousand-word lines don't stall tokenization."""
    if max_words <= 0:
        return text
    words = text.split()
    if len(words) <= max_words:
        return " ".join(words)
    start = rng.randint(0, len(words) - max_words) if rng is not None else 0
    return " ".join(words[start : start + max_words])


class MixedArabicDataset(Dataset):
    """Epoch-shuffled dataset mixing diacritized lines with optional plain Arabic lines.

    Guarantees at least one diacritized (`plain=False`) item per `batch_size` window
    whenever `batch_size >= 2`, preventing all-plain batches that leave `head`/`slot`
    unused under DDP.
    """

    def __init__(
        self,
        diac_corpus: ByteOffsetCorpus,
        plain_corpus: Optional[ByteOffsetCorpus] = None,
        plain_ratio: float = 0.4,
        batch_size: int = 4,
        seed: int = 42,
        max_words: int = 160,
        epoch: int = 0,
    ):
        if len(diac_corpus) == 0:
            raise ValueError("Diacritized corpus is empty.")
        self.diac_corpus = diac_corpus
        self.plain_corpus = plain_corpus if (plain_corpus is not None and len(plain_corpus) > 0) else None
        self.plain_ratio = 0.0 if self.plain_corpus is None else max(0.0, min(0.9, float(plain_ratio)))
        self.batch_size = max(1, int(batch_size))
        self.seed = seed
        self.max_words = max_words

        self.epoch = epoch
        self._schedule: List[bool] = []
        self._diac_perm: List[int] = []
        self._plain_perm: List[int] = []
        self._diac_rank: List[int] = []
        self._plain_rank: List[int] = []
        self.set_epoch(epoch)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        rng = random.Random(self.seed + epoch * 1009)
        n_diac = len(self.diac_corpus)
        self._diac_perm = list(range(n_diac))
        rng.shuffle(self._diac_perm)

        if self.plain_corpus is None or self.plain_ratio <= 0.0:
            self._schedule = [False] * n_diac
            self._plain_perm = []
            self._diac_rank = list(range(n_diac))
            self._plain_rank = []
            return

        # Compute total steps per epoch keeping every diacritized sample once
        n_total = max(n_diac, int(round(n_diac / max(1.0 - self.plain_ratio, 1e-4))))
        # Construct block schedule so every `batch_size` slice has >= 1 diacritized item (when B >= 2)
        if self.batch_size >= 2:
            # Must be an exact multiple of batch_size so every slice [k*B : (k+1)*B] keeps slot 0 diacritized
            cycle = self.batch_size * max(1, math.ceil(10 / self.batch_size))
            n_plain_per_cycle = min(
                cycle - (cycle // self.batch_size),
                int(round(cycle * self.plain_ratio)),
            )
            candidates = [i for i in range(cycle) if (i % self.batch_size) != 0]
            rng.shuffle(candidates)
            chosen = set(candidates[:n_plain_per_cycle])
            block_slots = [i in chosen for i in range(cycle)]
            schedule = (block_slots * (n_total // cycle + 1))[:n_total]
        else:
            schedule = [rng.random() < self.plain_ratio for _ in range(n_total)]

        # Ensure exact correspondence with available diacritized count (cycle perm if tiny rounding diff)
        self._schedule = schedule
        self._diac_rank, self._plain_rank = [], []
        nd = npl = 0
        for is_plain in self._schedule:
            self._diac_rank.append(nd)
            self._plain_rank.append(npl)
            if is_plain:
                npl += 1
            else:
                nd += 1
        n_plain = len(self.plain_corpus)
        self._plain_perm = list(range(n_plain))
        rng.shuffle(self._plain_perm)

    def __len__(self) -> int:
        return len(self._schedule)

    def __getitem__(self, idx: int) -> Tuple[str, bool]:
        is_plain = self._schedule[idx]
        rng = random.Random(self.seed + self.epoch * 10007 + idx)
        if is_plain and self.plain_corpus is not None:
            p_idx = self._plain_perm[self._plain_rank[idx] % len(self._plain_perm)]
            txt = self.plain_corpus[p_idx]
            return _crop_to_word_window(txt, self.max_words, rng), True
        d_idx = self._diac_perm[self._diac_rank[idx] % len(self._diac_perm)]
        txt = self.diac_corpus[d_idx]
        return _crop_to_word_window(txt, self.max_words, rng), False


class FDACollator:
    """Encode `(text, is_plain)` tuples with shared `encode` / `encode_prefix_pair` + `collate`."""

    def __init__(
        self,
        tok,
        max_seq_len: int = 384,
        max_slots: int = MAX_SLOTS,
        prefix_mode: bool = False,
        sep_id: Optional[int] = None,
    ):
        self.tok = tok
        self.pad_id = get_pad_id(tok)
        self.max_seq_len = max_seq_len
        self.max_slots = max_slots
        self.prefix_mode = prefix_mode
        self.sep_id = get_sep_id(tok) if sep_id is None else sep_id

    def _truncate(self, item: tuple, limit: int) -> tuple:
        if len(item[0]) <= limit:
            return item
        return tuple(x[:limit] for x in item)

    def __call__(self, samples: Sequence[Tuple[str, bool]]) -> Dict[str, object]:
        encoded: List[tuple] = []
        for text, is_plain in samples:
            s = text.strip()
            if not s:
                continue
            if self.prefix_mode and not is_plain:
                half_lim = max(8, (self.max_seq_len - 1) // 2)
                # Pre-encode to verify length <= half_lim; crop prefix/target symmetrically if needed
                pair = encode_prefix_pair(self.tok, s, sep_id=self.sep_id, max_slots=self.max_slots)
                if not pair[0]:
                    continue
                if len(pair[0]) > self.max_seq_len:
                    # Drop from target length cleanly via words until within max_seq_len
                    words = s.split()
                    while len(words) > 2 and len(pair[0]) > self.max_seq_len:
                        words = words[: max(1, len(words) * 3 // 4)]
                        pair = encode_prefix_pair(
                            self.tok, " ".join(words), sep_id=self.sep_id, max_slots=self.max_slots
                        )
                    if len(pair[0]) > self.max_seq_len:
                        pair = self._truncate(pair, half_lim * 2 + 1)
                if pair[0]:
                    encoded.append(pair)
            else:
                item = encode(self.tok, s, max_slots=self.max_slots, plain=is_plain)
                item = self._truncate(item, self.max_seq_len)
                if item[0]:
                    if self.prefix_mode:
                        # Keep homogeneous 5-tuples when mixing plain items into prefix batches
                        item = item + ([1] * len(item[0]),)
                    encoded.append(item)

        if not encoded:
            fallback = encode(self.tok, "الله", max_slots=self.max_slots, plain=False)
            if self.prefix_mode:
                fallback = fallback + ([1] * len(fallback[0]),)
            encoded.append(fallback)
        return collate(encoded, self.pad_id, max_slots=self.max_slots)
