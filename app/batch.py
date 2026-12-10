"""Process valid FASTA records in one sparse batch and format CSV output safely."""

import csv
import io

from app.prediction import predict, sparse_features
from app.protein_input import InvalidInput, prepare, read_batch


def process_batch(raw, predictor):
    proteins, rows, valid_rows = [], [], []
    for record in read_batch(raw):
        row = {"sequence_id": record.identifier, "length": None, "status": "", "category": "",
               "arg_score": None, "input_quality": "", "processing_status": "Rejected"}
        rows.append(row)
        try:
            protein = prepare(record)
        except InvalidInput as error:
            row["input_quality"] = str(error)
        else:
            row["length"] = protein.encoded.length
            row["input_quality"] = " ".join(protein.warnings)
            proteins.append(protein)
            valid_rows.append(row)
    if proteins:
        for row, result in zip(valid_rows, predict(predictor, sparse_features(proteins)), strict=True):
            row.update(status=result.status, category=result.category or "", arg_score=result.arg_score,
                       processing_status="Scored")
    return rows


def export_csv(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    for original in rows:
        row = original.copy()
        identifier = row["sequence_id"]
        if identifier.startswith(("=", "+", "-", "@", "\t", "\r")):
            row["sequence_id"] = "'" + identifier
        writer.writerow(row)
    return stream.getvalue()
