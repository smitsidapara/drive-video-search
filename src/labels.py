"""Queries and hand-made labels, stored as CSV so that they can be read and committed.

A clip is named by drive and number, not by its database id, because ids change
when drives are added. Rows hold the query text: editing a query drops its labels.
"""
import csv
from pathlib import Path

from src.kitti import CLIP_SECONDS

FIELDS = ["drive", "clip", "query", "match"]


def read_queries(path):
    with open(path, newline="", encoding="utf-8") as f:
        queries = [row["query"].strip() for row in csv.DictReader(f)]
    if len(set(queries)) != len(queries):
        raise ValueError(f"{path} contains a query twice")
    return queries


def clip_keys(db):
    """{clip id: (drive, clip number)}"""
    return {r["id"]: (r["drive"], int(r["start_s"] // CLIP_SECONDS))
            for r in db.execute("SELECT id, drive, start_s FROM clips ORDER BY id")}


def read_labels(path):
    """{(drive, clip number, query): True or False}"""
    if not Path(path).exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {(r["drive"], int(r["clip"]), r["query"]): r["match"] == "1" for r in csv.DictReader(f)}


def write_labels(path, labels):
    temporary = Path(path).with_suffix(".tmp")  # a crash while writing must not destroy finished labels
    with open(temporary, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows((*key, int(match)) for key, match in sorted(labels.items()))
    temporary.replace(path)
