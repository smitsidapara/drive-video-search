"""Find clips, by measured values or by text.

A text ranker has one method:

    scores(query) -> array with one score per frame, higher = better match
"""
import zlib

import numpy as np

from src.query_parser import find_class

PATH_HALF_WIDTH = 1.5  # metres to each side of the camera, as in Project 1


class RandomRanker:
    """Baseline: guess. Any real search has to beat this clearly."""

    def __init__(self, frame_count):
        self.frame_count = frame_count

    def scores(self, query):
        # Same query, same guess, so that results can be repeated.
        return np.random.default_rng(zlib.crc32(query.encode())).random(self.frame_count)


class ClipRanker:
    """Compare the sentence with every frame in CLIP's shared space."""

    def __init__(self, embeddings, encoder):
        self.embeddings = embeddings  # (frames, D) or (frames, tiles, D), all vectors of length 1
        self.encoder = encoder        # encoder.text(sentence) -> (D,), length 1

    def scores(self, query):
        similar = self.embeddings @ self.encoder.text(query)  # dot product = cosine similarity
        # With tiles, a frame is as good as its best tile: a cyclist only has to be in one of them.
        return similar.max(axis=1) if similar.ndim == 2 else similar


class DetectorRanker:
    """Baseline without CLIP: does YOLO report the class that the query names?"""

    def __init__(self, db, frame_count):
        self.random = RandomRanker(frame_count)
        self.confidence = {}  # class -> highest detector score per frame
        for r in db.execute("SELECT frame_id, class, MAX(score) AS score FROM objects GROUP BY frame_id, class"):
            self.confidence.setdefault(r["class"], np.zeros(frame_count))[r["frame_id"]] = r["score"]

    def scores(self, query):
        # Frames without the object are all equal. A tiny random part keeps them from being
        # sorted by drive, which would be luck that looks like skill.
        return self.confidence.get(find_class(query), 0) + 1e-6 * self.random.scores(query)


def best_clips(db, scores, k=10):
    """Turn frame scores into the k best clips. A clip is as good as its best frame.

    Frames with score -inf are left out.
    """
    results, seen = [], set()
    clip_of = dict(db.execute("SELECT id, clip_id FROM frames").fetchall())
    for frame_id in np.argsort(-np.asarray(scores), kind="stable"):
        if scores[frame_id] == -np.inf:
            break  # sorted, so only excluded frames are left
        clip = clip_of[int(frame_id)]
        if clip not in seen:
            seen.add(clip)
            results.append(_describe(db, int(frame_id), score=float(scores[frame_id])))
            if len(results) == k:
                break
    return results


def _conditions(object_class, max_distance, max_ttc, sensor, min_score):
    """SQL condition and its values, for objects that fit all limits at once."""
    column = {"lidar": "lidar_m", "camera": "camera_m"}[sensor]  # never put user text into SQL
    where, values = [f"o.{column} IS NOT NULL", "o.score >= ?"], [min_score]
    if object_class:
        where.append("o.class = ?")
        values.append(object_class)
    if max_distance is not None:
        where.append(f"o.{column} <= ?")
        values.append(max_distance)
    if max_ttc is not None:
        # Without the path check, every parked car that we pass would count.
        where.append("o.ttc_s <= ? AND ABS(o.lateral_m) <= ?")
        values += [max_ttc, PATH_HALF_WIDTH]
    return column, " AND ".join(where), values


def measured_clips(db, object_class=None, max_distance=None, sensor="lidar", min_score=0.5, k=10, max_ttc=None):
    """Clips with an object that fits, nearest first, or lowest TTC first if max_ttc is given."""
    column, where, values = _conditions(object_class, max_distance, max_ttc, sensor, min_score)
    order = column if max_ttc is None else "ttc_s"
    # With MIN(), SQLite takes the other columns from the row that has the minimum.
    rows = db.execute(
        f"""SELECT f.id AS frame_id, o.class AS class, o.{column} AS metres, o.ttc_s AS ttc, MIN(o.{order}) AS best
            FROM objects o JOIN frames f ON f.id = o.frame_id
            WHERE {where} GROUP BY f.clip_id ORDER BY best LIMIT ?""", (*values, k)).fetchall()
    return [_describe(db, r["frame_id"], object_class=r["class"], metres=round(r["metres"], 1),
                      ttc=None if r["ttc"] is None else round(r["ttc"], 1)) for r in rows]


def combined_clips(db, scores, object_class=None, max_distance=None, sensor="lidar", min_score=0.5, k=10, max_ttc=None):
    """Rank by text, but only among frames with an object that fits the limits.

    The limits are facts, so they filter. The text score is only good for ranking, so it ranks.
    """
    _, where, values = _conditions(object_class, max_distance, max_ttc, sensor, min_score)
    fits = [r[0] for r in db.execute(f"SELECT DISTINCT o.frame_id FROM objects o WHERE {where}", values)]
    masked = np.full(len(scores), -np.inf)
    masked[fits] = np.asarray(scores)[fits]
    return best_clips(db, masked, k)


def _describe(db, frame_id, **extra):
    row = db.execute(
        """SELECT c.id AS clip_id, c.drive, c.start_s, c.end_s, f.id AS frame_id, f.time_s
           FROM frames f JOIN clips c ON c.id = f.clip_id WHERE f.id = ?""", (frame_id,)).fetchone()
    return {**dict(row), **extra}
