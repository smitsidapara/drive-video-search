"""Web API and search page.

python -m uvicorn app:create_app --factory
Then open http://127.0.0.1:8000. All endpoints are listed at /docs.

Environment variables:
INDEX_DIR     folder with index.db and the vectors (default: outputs)
RANKER        "tiles" to search with tiles.npy instead of embeddings.npy
PARSER_MODEL  name of a model in LM Studio that splits sentences (default: regular expression)
PARSER_URL    its address, if not http://127.0.0.1:1234/v1
"""
import os
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from src.database import connect
from src.query_parser import LocalModel, parse_with_model, parse_with_regex
from src.search import ClipRanker, RandomRanker, best_clips, combined_clips, measured_clips

HERE = Path(__file__).parent


def load_ranker(index_dir, frame_count, encoder=None):
    """CLIP if the index has embeddings, otherwise the random baseline."""
    path = Path(index_dir) / ("tiles.npy" if os.environ.get("RANKER") == "tiles" else "embeddings.npy")
    if not path.exists():
        return RandomRanker(frame_count)
    embeddings = np.load(path)
    if len(embeddings) != frame_count:
        raise ValueError(f"{path} has {len(embeddings)} rows, but the database has {frame_count} frames. "
                         "Run build_index.py again.")
    if encoder is None:
        from src.encoder import Encoder
        encoder = Encoder()
    return ClipRanker(embeddings, encoder)


def load_parser():
    name = os.environ.get("PARSER_MODEL")
    if not name:
        return parse_with_regex
    model = LocalModel(name, os.environ.get("PARSER_URL", "http://127.0.0.1:1234/v1"), timeout=20)
    return lambda sentence: parse_with_model(sentence, model)[0]


def create_app(index_dir=None, ranker=None):
    index_dir = Path(index_dir or os.environ.get("INDEX_DIR", "outputs"))
    database = index_dir / "index.db"
    db = connect(database)
    frame_count = db.execute("SELECT COUNT(*) FROM frames").fetchone()[0]
    db.close()
    ranker = ranker or load_ranker(index_dir, frame_count)
    parse = load_parser()

    app = FastAPI(title="Driving video search")

    def query(function, *args, **kwargs):
        db = connect(database)  # one connection per request, because requests run in different threads
        try:
            return function(db, *args, **kwargs)
        finally:
            db.close()

    @app.get("/healthz")
    def health():
        return {"status": "ok", "frames": frame_count, "ranker": type(ranker).__name__}

    @app.get("/search/sentence")
    def sentence(q: str = Query(min_length=1, max_length=200), k: int = Query(10, ge=1, le=50)):
        """One sentence with everything, such as "cyclist closer than 10 m"."""
        parsed = parse(q)
        limits = {"max_distance": parsed.max_distance, "max_ttc": parsed.max_ttc}
        if not any(limits.values()):  # nothing measured, so CLIP decides alone and YOLO can't hide a clip
            clips = query(best_clips, ranker.scores(parsed.text or q), k)
        elif parsed.text:
            clips = query(combined_clips, ranker.scores(parsed.text), parsed.object_class, k=k, **limits)
        else:
            clips = query(measured_clips, parsed.object_class, k=k, **limits)
        return {"ranker": type(ranker).__name__, "understood": parsed, "clips": clips}

    @app.get("/search/text")
    def text(q: str = Query(min_length=1, max_length=200), k: int = Query(10, ge=1, le=50)):
        return {"ranker": type(ranker).__name__, "clips": query(best_clips, ranker.scores(q), k)}

    @app.get("/search/measured")
    def measured(object_class: str | None = None,
                 max_distance: float | None = Query(None, gt=0),
                 max_ttc: float | None = Query(None, gt=0),
                 sensor: Literal["lidar", "camera"] = "lidar",
                 k: int = Query(10, ge=1, le=50)):
        return {"clips": query(measured_clips, object_class, max_distance, sensor, k=k, max_ttc=max_ttc)}

    @app.get("/frames/{frame_id}")
    def frame(frame_id: int):
        row = query(lambda db: db.execute("SELECT path FROM frames WHERE id = ?", (frame_id,)).fetchone())
        if row is None or not Path(row["path"]).exists():
            raise HTTPException(404, "Frame not found")
        return FileResponse(row["path"])

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(HERE / "static" / "index.html")

    return app
