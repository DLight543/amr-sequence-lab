"""Bounded plain-text protein and FASTA handling for the application."""

import re
from dataclasses import dataclass

from kmer_encoder import ALPHABET, K, EncodedProtein, encode_protein

MAX_UPLOAD = 256 * 1024
MAX_RECORDS = 100
MAX_LENGTH = 10_000
MAX_HEADER = 200
ACCEPTED = frozenset(ALPHABET + "BJOUXZ")
WHITESPACE = re.compile(r"[ \t\r\n]+")


class InvalidInput(ValueError):
    """An input error suitable for display in the application."""


@dataclass(frozen=True)
class Record:
    identifier: str
    sequence: str


@dataclass(frozen=True)
class PreparedProtein:
    identifier: str
    encoded: EncodedProtein
    warnings: tuple[str, ...]


def bounded_text(value):
    if len(value) > MAX_UPLOAD:
        raise InvalidInput("Input exceeds 256 KiB. Submit a smaller sequence or FASTA file.")
    try:
        text = value.decode("ascii") if isinstance(value, bytes) else value.encode("ascii").decode("ascii")
    except UnicodeError as error:
        raise InvalidInput("Use plain ASCII text with amino-acid letters and optional FASTA headers.") from error
    if not text.strip():
        raise InvalidInput("Enter a protein sequence or upload a nonempty FASTA file.")
    return text


def parse_fasta(text, limit=MAX_RECORDS):
    records = []
    identifiers = set()
    identifier = None
    parts = []
    for line in text.split("\n"):
        line = line.strip(" \t\r")
        if not line:
            continue
        if line.startswith(">"):
            if identifier is not None:
                records.append(Record(identifier, "\n".join(parts)))
            if len(records) >= limit:
                if limit == 1:
                    raise InvalidInput("This page accepts one FASTA record. Use Batch prediction for multiple records.")
                raise InvalidInput(f"Batch uploads support at most {limit} records.")
            header = line[1:].strip(" \t")
            if not header or len(header) > MAX_HEADER or any(ord(char) < 32 and char != "\t" for char in header):
                raise InvalidInput(f"Every FASTA header needs a printable identifier and at most {MAX_HEADER} characters.")
            identifier = header.split()[0]
            if identifier in identifiers:
                raise InvalidInput(f"Duplicate FASTA identifier: {identifier}. Give each record a unique name.")
            identifiers.add(identifier)
            parts = []
        elif identifier is None:
            raise InvalidInput("A FASTA upload must begin with a > header.")
        else:
            parts.append(line)
    if identifier is None:
        raise InvalidInput("A FASTA upload requires at least one > header.")
    records.append(Record(identifier, "\n".join(parts)))
    return records


def read_single(value):
    text = bounded_text(value)
    if text.lstrip(" \t\r\n").startswith(">"):
        return parse_fasta(text, 1)[0]
    return Record("pasted-protein", text)


def read_batch(value):
    return parse_fasta(bounded_text(value))


def prepare(record):
    sequence = WHITESPACE.sub("", record.sequence).upper()
    if not sequence:
        raise InvalidInput("Sequence is empty.")
    if len(sequence) > MAX_LENGTH:
        raise InvalidInput(f"Sequence exceeds {MAX_LENGTH:,} residues.")
    bad = sorted(set(sequence) - ACCEPTED)
    if bad:
        characters = ", ".join(repr(char) for char in bad[:8])
        raise InvalidInput(f"Invalid sequence characters: {characters}. Use amino-acid letters without gap or stop symbols.")
    if len(sequence) < K:
        raise InvalidInput("At least three residues are required to form a 3-mer window.")
    encoded = encode_protein(sequence)
    if encoded.valid == 0:
        raise InvalidInput("No valid 3-mer windows. Include three consecutive standard amino acids.")
    nonstandard = sorted(set(sequence) - set(ALPHABET))
    warnings = (f"Nonstandard residues {', '.join(nonstandard)} preserved; {encoded.skipped} windows skipped.",) if nonstandard else ()
    return PreparedProtein(record.identifier, encoded, warnings)
