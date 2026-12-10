"""Deterministic, length-normalized sparse protein 3-mer encoding."""

from collections import Counter
from dataclasses import dataclass
from itertools import product

ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
K = 3
BASE = len(ALPHABET)
VOCABULARY = tuple("".join(letters) for letters in product(ALPHABET, repeat=K))
RESIDUE_INDEX = {residue: index for index, residue in enumerate(ALPHABET)}
RTOL = 1e-6
ATOL = 1e-8


@dataclass(frozen=True)
class EncodedProtein:
    """Sorted sparse counts and an audit of every possible window."""

    counts: dict[int, int]
    length: int
    possible: int
    valid: int

    @property
    def skipped(self):
        return self.possible - self.valid


def encode_protein(sequence: str) -> EncodedProtein:
    """Count triplets by base-20 column index without changing the sequence."""
    counts = Counter()
    index = streak = valid = 0
    for residue in sequence:
        digit = RESIDUE_INDEX.get(residue)
        if digit is None:
            index = streak = 0
            continue
        index = (index % (BASE ** (K - 1))) * BASE + digit
        streak += 1
        if streak >= K:
            counts[index] += 1
            valid += 1
    length = len(sequence)
    return EncodedProtein(dict(sorted(counts.items())), length, max(0, length - K + 1), valid)


def normalized_values(encoded: EncodedProtein):
    """Yield count / full original length in the same order as the columns."""
    return (count / encoded.length for count in encoded.counts.values())
