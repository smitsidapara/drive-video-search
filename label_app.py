"""Page for labelling every clip for every query, in random order and without any scores.

python -m uvicorn label_app:create_app --factory --port 8001
"""
import os
import random
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.database import connect
from src.labels import clip_keys, read_labels, read_queries, write_labels

HERE = Path(__file__).parent


class Answer(BaseModel):
    matches: list[str]  # the queries that match; all others are saved as "no match"


def create_app(index_dir=None, labels_dir=None):
    index_dir = Path(index_dir or os.environ.get("INDEX_DIR", "outputs"))
    labels_dir = Path(labels_dir or HERE / "labels")
    queries, path, lock = read_queries(labels_dir / "queries.csv"), labels_dir / "labels.csv", threading.Lock()

    db = connect(index_dir / "index.db")
    keys = clip_keys(db)
    paths, frames = {}, {}
    for r in db.execute("SELECT id, clip_id, path FROM frames ORDER BY id"):
        paths[r["id"]] = r["path"]
        frames.setdefault(r["clip_id"], []).append(r["id"])
    db.close()
    order = sorted(keys)
    random.Random(0).shuffle(order)  # neighbouring clips look alike and would be labelled out of habit

    app = FastAPI(title="Label clips")

    @app.get("/api/clips")
    def clips():
        labels = read_labels(path)
        return {"queries": queries, "clips": [
            {"id": c, "frames": frames[c],
             "done": all((*keys[c], q) in labels for q in queries),
             "matches": [q for q in queries if labels.get((*keys[c], q))]} for c in order]}

    @app.post("/api/clips/{clip_id}")
    def save(clip_id: int, answer: Answer):
        if clip_id not in keys or not set(answer.matches) <= set(queries):
            raise HTTPException(422, "Unknown clip or query")
        with lock:
            labels = read_labels(path)
            labels.update({(*keys[clip_id], q): q in answer.matches for q in queries})
            write_labels(path, labels)
        return {"saved": len(queries)}

    @app.get("/frames/{frame_id}")
    def frame(frame_id: int):
        if frame_id not in paths:
            raise HTTPException(404, "Frame not found")
        return FileResponse(paths[frame_id], headers={"Cache-Control": "max-age=3600"})

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(HERE / "static" / "label.html")

    return app
