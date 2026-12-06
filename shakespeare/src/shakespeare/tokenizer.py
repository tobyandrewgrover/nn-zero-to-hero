"""Character-level BPE: start from the alphabet, then learn merges up to a target vocab size.

Training (greedy, like GPT-2's BPE):
    1. Split the text into chunks (words with their leading space, punctuation runs,
       whitespace runs) so merges never cross a word boundary.
    2. Count every adjacent token pair, weighted by how often each chunk occurs.
    3. Merge the most frequent pair into a new token. Repeat until vocab_size.

Only chunks that contain the merged pair are touched each step, which keeps
training on the full Tiny Shakespeare text to a few seconds.
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

# GPT-2-style pre-tokenization, ASCII version (Tiny Shakespeare is plain ASCII)
SPLIT_PATTERN = r"'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"


class CharBPE:
    def __init__(self, alphabet: list[str], merges: list[tuple[int, int]] | None = None,
                 split_pattern: str = SPLIT_PATTERN):
        self.alphabet = sorted(alphabet)
        self.split_pattern = split_pattern
        self._split_re = re.compile(split_pattern)
        self.merges: list[tuple[int, int]] = []
        self.vocab: dict[int, str] = dict(enumerate(self.alphabet))
        self.stoi = {ch: i for i, ch in self.vocab.items()}
        self.ranks: dict[tuple[int, int], int] = {}
        self._cache: dict[str, list[int]] = {}
        for pair in merges or []:
            self._add_merge(pair)

    # ---- vocab -----------------------------------------------------------

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def _add_merge(self, pair: tuple[int, int]) -> int:
        new_id = len(self.vocab)
        self.merges.append(pair)
        self.ranks[pair] = len(self.merges) - 1
        self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
        self._cache.clear()
        return new_id

    # ---- training ----------------------------------------------------------

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> "CharBPE":
        """Learn merges until the vocab reaches vocab_size (or no pair occurs twice)."""
        assert not self.merges, "train() starts from the bare alphabet"
        chunk_counts = Counter(self._split_re.findall(text))
        words = [[self.stoi[c] for c in chunk] for chunk in chunk_counts]
        freqs = list(chunk_counts.values())

        pair_counts: Counter = Counter()
        where: dict[tuple[int, int], set[int]] = defaultdict(set)  # pair -> chunks containing it
        for w_ix, (w, f) in enumerate(zip(words, freqs)):
            for pair in zip(w, w[1:]):
                pair_counts[pair] += f
                where[pair].add(w_ix)

        while self.vocab_size < vocab_size:
            if not pair_counts:
                break
            pair, count = max(pair_counts.items(), key=lambda kv: kv[1])
            if count < 2:
                break
            new_id = self._add_merge(pair)
            if verbose:
                print(f"merge {len(self.merges):4d}: {self.vocab[pair[0]]!r} + {self.vocab[pair[1]]!r}"
                      f" -> {self.vocab[new_id]!r}  ({count:,})")

            for w_ix in list(where[pair]):
                w, f = words[w_ix], freqs[w_ix]
                # remove this chunk's old pairs, merge, add its new pairs
                for p in zip(w, w[1:]):
                    pair_counts[p] -= f
                    if pair_counts[p] <= 0:
                        del pair_counts[p]
                    where[p].discard(w_ix)
                w = _merge(w, pair, new_id)
                words[w_ix] = w
                for p in zip(w, w[1:]):
                    pair_counts[p] += f
                    where[p].add(w_ix)
            where.pop(pair, None)
        return self

    # ---- encode / decode ----------------------------------------------------

    def _encode_chunk(self, chunk: str) -> list[int]:
        ids = [self.stoi[c] for c in chunk]
        while len(ids) >= 2:
            # apply the earliest-learned merge present, exactly as in training
            pair = min(zip(ids, ids[1:]), key=lambda p: self.ranks.get(p, float("inf")))
            if pair not in self.ranks:
                break
            ids = _merge(ids, pair, self.alphabet_size + self.ranks[pair])
        return ids

    @property
    def alphabet_size(self) -> int:
        return len(self.alphabet)

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for chunk in self._split_re.findall(text):
            ids = self._cache.get(chunk)
            if ids is None:
                ids = self._cache[chunk] = self._encode_chunk(chunk)
            out.extend(ids)
        return out

    def decode(self, ids: list[int]) -> str:
        return "".join(self.vocab[i] for i in ids)

    # ---- save / load ---------------------------------------------------------

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "alphabet": self.alphabet,
            "split_pattern": self.split_pattern,
            "merges": self.merges,
        }))

    @classmethod
    def load(cls, path: str | Path) -> "CharBPE":
        d = json.loads(Path(path).read_text())
        return cls(d["alphabet"], [tuple(m) for m in d["merges"]], d["split_pattern"])


def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of pair in ids with new_id."""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out
