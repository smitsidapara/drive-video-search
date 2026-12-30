"""Compare the text rankers on the hand-made labels and write docs/results.md.

python evaluate.py
"""
import argparse
from pathlib import Path

import numpy as np

from src.database import connect
from src.labels import clip_keys, read_labels, read_queries
from src.metrics import average_precision, precision_at_k, random_guessing
from src.search import ClipRanker, DetectorRanker, best_clips


def evaluate(db, rankers, queries, labels):
    """One dict per query: matching clips, and (P@5, AP) for guessing and for each ranker."""
    keys = clip_keys(db)
    missing = sum((*key, q) not in labels for key in keys.values() for q in queries)
    if missing:
        raise SystemExit(f"{missing} of {len(keys) * len(queries)} labels are missing. Finish them in label_app.py.")
    rows = []
    for query in queries:
        truth = [labels[(*key, query)] for key in keys.values()]
        row = {"query": query, "clips": sum(truth), "Random": random_guessing(truth)}
        for name, ranker in rankers.items():
            ranking = best_clips(db, ranker.scores(query), k=len(keys))
            matches = [labels[(*keys[c["clip_id"]], query)] for c in ranking]
            row[name] = precision_at_k(matches), average_precision(matches)
        rows.append(row)
    return rows


def report(rows, names, clip_count):
    found = [r for r in rows if r["clips"]]  # without a match, every ranking is equally wrong
    if not found:
        raise SystemExit("No query has a matching clip.")
    lines = [f"{len(found)} queries with at least one match, {clip_count} clips. Written by `evaluate.py`.", "",
             "| Ranker | Precision@5 | Mean average precision |", "|---|---|---|"]
    best = np.mean([min(r["clips"], 5) / 5 for r in found])
    for name in names:
        lines.append(f"| {name} | {np.mean([r[name][0] for r in found]):.2f} | {np.mean([r[name][1] for r in found]):.2f} |")
    lines += [f"| *Best possible* | {best:.2f} | 1.00 |", "", "Average precision per query:", "",
              "| Query | Matching clips | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for r in rows:
        cells = [f"{r[n][1]:.2f}" if r["clips"] else "-" for n in names]
        lines.append(f"| {r['query']} | {r['clips']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default="outputs")
    parser.add_argument("--labels", default="labels")
    parser.add_argument("--out", default="docs/results.md")
    args = parser.parse_args()

    index, folder = Path(args.index), Path(args.labels)
    queries, labels = read_queries(folder / "queries.csv"), read_labels(folder / "labels.csv")
    db = connect(index / "index.db")
    if not labels:
        raise SystemExit("No labels yet. Make them with label_app.py.")
    from src.encoder import Encoder
    encoder = Encoder()
    plain, tiles = np.load(index / "embeddings.npy"), np.load(index / "tiles.npy")
    rankers = {"Detector labels": DetectorRanker(db, len(plain)),
               "CLIP": ClipRanker(plain, encoder), "CLIP with tiles": ClipRanker(tiles, encoder)}
    rows = evaluate(db, rankers, queries, labels)
    text = report(rows, ["Random", *rankers], len(clip_keys(db)))
    Path(args.out).write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
