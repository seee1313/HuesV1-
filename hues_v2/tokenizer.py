"""Lossless byte-level BPE tokenizer for Russian, English, and source code."""

from collections import Counter, defaultdict
import hashlib
import heapq
import json
from pathlib import Path
import re
from typing import Callable, Iterable


SPECIAL_TOKENS = [
    "<pad>",
    "<bos>",
    "<eos>",
    "<think>",
    "</think>",
    "<system>",
    "<user>",
    "<assistant>",
]


def _bytes_to_unicode() -> dict[int, str]:
    """Reversible mapping from raw bytes (0..255) to printable Unicode chars."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_PRETOKEN_RE = re.compile(
    r"->|=>|::| ?[A-Za-zА-Яа-яЁё_][A-Za-zА-Яа-яЁё0-9_]*| ?[0-9]+| ?[^\sA-Za-zА-Яа-яЁё0-9_]+|\s+"
)
_SPECIAL_RE = re.compile(
    "(" + "|".join(re.escape(tok) for tok in SPECIAL_TOKENS) + ")"
)


class ByteBPETokenizer:
    """Self-contained byte-level BPE tokenizer with zero <unk> tokens."""

    def __init__(self, special_tokens: list[str] | None = None) -> None:
        self.special_tokens = list(special_tokens or SPECIAL_TOKENS)
        self._special_set = set(self.special_tokens)
        self.byte_encoder = _bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}

        self.token_to_id: dict[str, int] = {}
        self.id_to_token: dict[int, str] = {}
        self.merges: list[tuple[str, str]] = []
        self.bpe_ranks: dict[tuple[str, str], int] = {}
        self._bpe_cache: dict[str, tuple[str, ...]] = {}
        self._init_base_vocab()

    def _init_base_vocab(self) -> None:
        self.token_to_id.clear()
        self.id_to_token.clear()
        idx = 0
        for tok in self.special_tokens:
            self.token_to_id[tok] = idx
            self.id_to_token[idx] = tok
            idx += 1
        for b in range(256):
            ch = self.byte_encoder[b]
            self.token_to_id[ch] = idx
            self.id_to_token[idx] = ch
            idx += 1

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def signature(self) -> str:
        """Deterministic compact fingerprint of this tokenizer's token ID mapping."""
        h = hashlib.sha256()
        h.update(str(self.vocab_size).encode("ascii"))
        for tok in self.special_tokens:
            h.update(b"\x00")
            h.update(tok.encode("utf-8"))
        for a, b in self.merges:
            h.update(b"\x00")
            h.update(a.encode("utf-8"))
            h.update(b"\x01")
            h.update(b.encode("utf-8"))
        return h.hexdigest()[:16]

    @property
    def pad_id(self) -> int:
        return self.token_to_id["<pad>"]

    @property
    def bos_id(self) -> int:
        return self.token_to_id["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.token_to_id["<eos>"]

    @property
    def think_start_id(self) -> int:
        return self.token_to_id["<think>"]

    @property
    def think_end_id(self) -> int:
        return self.token_to_id["</think>"]

    def _word_to_byte_ids(self, piece: str) -> tuple[int, ...]:
        offset = len(self.special_tokens)
        # Note: _init_base_vocab inserts byte 0..255 sequentially starting at len(special_tokens)
        return tuple(offset + b for b in piece.encode("utf-8"))

    def _word_to_byte_symbols(self, piece: str) -> tuple[str, ...]:
        return tuple(self.byte_encoder[b] for b in piece.encode("utf-8"))

    def train(
        self,
        texts: Iterable[str],
        vocab_size: int = 32768,
        min_frequency: int = 2,
        progress_fn: Callable[[int, int, int], None] | None = None,
    ) -> None:
        """
        Train BPE merge rules using incremental inverted indexing + lazy max-heap (O(N log P)).
        """
        min_vocab = len(self.special_tokens) + 256
        if vocab_size < min_vocab:
            raise ValueError(f"vocab_size must be >= {min_vocab}")

        self._init_base_vocab()
        self.merges = []
        self.bpe_ranks = {}
        self._bpe_cache.clear()

        word_freq: Counter[tuple[int, ...]] = Counter()
        for text in texts:
            for seg in _SPECIAL_RE.split(text):
                if not seg or seg in self._special_set:
                    continue
                for piece in _PRETOKEN_RE.findall(seg):
                    word_freq[self._word_to_byte_ids(piece)] += 1

        if not word_freq:
            return

        # Indexed integer representation of unique words + frequencies
        word_seqs: list[list[int]] = [list(w) for w in word_freq.keys()]
        word_freqs: list[int] = list(word_freq.values())

        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        pair_to_words: dict[tuple[int, int], set[int]] = defaultdict(set)

        for w_idx, (seq, freq) in enumerate(zip(word_seqs, word_freqs)):
            if len(seq) < 2:
                continue
            for i in range(len(seq) - 1):
                pair = (seq[i], seq[i + 1])
                pair_counts[pair] += freq
                pair_to_words[pair].add(w_idx)

        heap: list[tuple[int, tuple[int, int]]] = [
            (-cnt, pair) for pair, cnt in pair_counts.items() if cnt >= min_frequency
        ]
        heapq.heapify(heap)

        target_merges = vocab_size - len(self.token_to_id)
        for rank in range(target_merges):
            best_pair = None
            best_freq = 0
            while heap:
                neg_cnt, cand = heapq.heappop(heap)
                cur_cnt = pair_counts.get(cand, 0)
                if cur_cnt == -neg_cnt and cur_cnt >= min_frequency:
                    best_pair = cand
                    best_freq = cur_cnt
                    break

            if best_pair is None:
                break

            id_a, id_b = best_pair
            tok_a = self.id_to_token[id_a]
            tok_b = self.id_to_token[id_b]
            merged_tok = tok_a + tok_b

            self.merges.append((tok_a, tok_b))
            self.bpe_ranks[(tok_a, tok_b)] = rank

            if merged_tok in self.token_to_id:
                merged_id = self.token_to_id[merged_tok]
            else:
                merged_id = len(self.token_to_id)
                self.token_to_id[merged_tok] = merged_id
                self.id_to_token[merged_id] = merged_tok

            affected_words = list(pair_to_words.get(best_pair, ()))
            touched_pairs: set[tuple[int, int]] = set()

            for w_idx in affected_words:
                seq = word_seqs[w_idx]
                n = len(seq)
                if n < 2:
                    continue
                freq = word_freqs[w_idx]

                # Remove old adjacent pairs for this word
                for i in range(n - 1):
                    p = (seq[i], seq[i + 1])
                    pair_counts[p] -= freq
                    s = pair_to_words.get(p)
                    if s is not None:
                        s.discard(w_idx)
                    touched_pairs.add(p)

                # Merge occurrences of (id_a, id_b) -> merged_id
                new_seq: list[int] = []
                i = 0
                while i < n:
                    if i < n - 1 and seq[i] == id_a and seq[i + 1] == id_b:
                        new_seq.append(merged_id)
                        i += 2
                    else:
                        new_seq.append(seq[i])
                        i += 1
                word_seqs[w_idx] = new_seq

                # Register new adjacent pairs for this word
                for i in range(len(new_seq) - 1):
                    p = (new_seq[i], new_seq[i + 1])
                    pair_counts[p] += freq
                    pair_to_words[p].add(w_idx)
                    touched_pairs.add(p)

            for p in touched_pairs:
                cnt = pair_counts.get(p, 0)
                if cnt <= 0:
                    pair_counts.pop(p, None)
                    pair_to_words.pop(p, None)
                elif cnt >= min_frequency:
                    heapq.heappush(heap, (-cnt, p))

            if progress_fn is not None and (
                (rank + 1) % 1000 == 0 or rank + 1 == target_merges
            ):
                progress_fn(rank + 1, target_merges, best_freq)

    def _bpe(self, piece: str) -> tuple[str, ...]:
        cached = self._bpe_cache.get(piece)
        if cached is not None:
            return cached

        word = self._word_to_byte_symbols(piece)
        if len(word) < 2 or not self.bpe_ranks:
            if len(self._bpe_cache) < 131072:
                self._bpe_cache[piece] = word
            return word

        while len(word) >= 2:
            best_pair = None
            best_rank = None
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                rank = self.bpe_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            merged = a + b
            new_word: list[str] = []
            i = 0
            n = len(word)
            while i < n:
                if i < n - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(merged)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)

        if len(self._bpe_cache) < 131072:
            self._bpe_cache[piece] = word
        return word

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        ids: list[int] = [self.bos_id] if add_bos else []
        for seg in _SPECIAL_RE.split(text):
            if not seg:
                continue
            if seg in self._special_set:
                ids.append(self.token_to_id[seg])
                continue
            for piece in _PRETOKEN_RE.findall(seg):
                for bpe_tok in self._bpe(piece):
                    ids.append(self.token_to_id[bpe_tok])
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        byte_buf = bytearray()
        chunks: list[str] = []

        for idx in ids:
            tok = self.id_to_token.get(int(idx))
            if tok is None:
                continue
            if tok in self._special_set:
                if not skip_special:
                    if byte_buf:
                        chunks.append(byte_buf.decode("utf-8", errors="replace"))
                        byte_buf.clear()
                    chunks.append(tok)
                continue
            for ch in tok:
                byte_buf.append(self.byte_decoder[ch])

        if byte_buf:
            chunks.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(chunks)

    def to_dict(self) -> dict:
        return {
            "special_tokens": self.special_tokens,
            "merges": [list(pair) for pair in self.merges],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ByteBPETokenizer":
        tok = cls(special_tokens=data.get("special_tokens", SPECIAL_TOKENS))
        tok.merges = [(a, b) for a, b in data.get("merges", [])]
        tok.bpe_ranks = {pair: i for i, pair in enumerate(tok.merges)}
        for a, b in tok.merges:
            merged = a + b
            if merged not in tok.token_to_id:
                new_id = len(tok.token_to_id)
                tok.token_to_id[merged] = new_id
                tok.id_to_token[new_id] = merged
        return tok

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
