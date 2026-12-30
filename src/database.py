"""Store clips, frames and measured objects in SQLite."""
import csv
import math
import sqlite3
from pathlib import Path

from src.kitti import drive_number, read_frames
from src.ttc import filter_track

SCHEMA = """
CREATE TABLE clips (
    id INTEGER PRIMARY KEY,
    drive TEXT NOT NULL,
    start_s REAL NOT NULL,
    end_s REAL NOT NULL
);
CREATE TABLE frames (
    id INTEGER PRIMARY KEY,       -- also the row in embeddings.npy
    clip_id INTEGER NOT NULL REFERENCES clips(id),
    drive TEXT NOT NULL,
    frame INTEGER NOT NULL,
    time_s REAL NOT NULL,
    path TEXT NOT NULL,
    UNIQUE (drive, frame)
);
CREATE TABLE objects (
    frame_id INTEGER NOT NULL REFERENCES frames(id),
    track_id INTEGER NOT NULL,
    class TEXT NOT NULL,
    score REAL NOT NULL,          -- how sure the detector was, 0 to 1
    camera_m REAL,
    lidar_m REAL,
    lateral_m REAL,               -- sideways from the camera, right is positive
    ttc_s REAL                    -- time to collision, only if clearly closing in
);
CREATE INDEX objects_class ON objects (class);
CREATE INDEX frames_clip ON frames (clip_id);
"""


def connect(path):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run build_index.py first.")
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    return db


def create(path):
    """New empty database. Replaces an old one, so an index never mixes two runs."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).unlink(missing_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    return db


def add_drive(db, drive_dir):
    """Add all frames of one drive, cut into clips. Returns the number of frames."""
    drive, frames = drive_number(drive_dir), read_frames(drive_dir)
    clip_ids = {}
    for frame, time, clip, path in frames:
        if clip not in clip_ids:
            times = [t for _, t, c, _ in frames if c == clip]
            clip_ids[clip] = db.execute(
                "INSERT INTO clips (drive, start_s, end_s) VALUES (?, ?, ?)",
                (drive, min(times), max(times))).lastrowid
        # Frame ids count from 0 so that they match the rows of the embedding array.
        next_id = db.execute("SELECT COUNT(*) FROM frames").fetchone()[0]
        db.execute("INSERT INTO frames VALUES (?, ?, ?, ?, ?, ?)",
                   (next_id, clip_ids[clip], drive, frame, time, path))
    db.commit()
    return len(frames)


def add_objects(db, drive, csv_path, camera=None):
    """Add Project 1's tracks_<drive>.csv. Returns the number of objects.

    TTC comes from the LiDAR distances. The sideways position needs `camera` from read_camera.
    """
    ids = {r["frame"]: r["id"] for r in db.execute("SELECT id, frame FROM frames WHERE drive = ?", (drive,))}
    number = lambda text: float(text) if text else None  # an empty cell means "not measured"
    with open(csv_path, newline="", encoding="utf-8") as f:
        table = list(csv.DictReader(f))
    tracks = {}
    for r in table:
        tracks.setdefault(r["id"], []).append(r)
    for track in tracks.values():
        track.sort(key=lambda r: int(r["frame"]))
        _, _, ttc = filter_track([float(r["time"]) for r in track],
                                 [float(r["lidar_m"] or "nan") for r in track])
        for r, seconds in zip(track, ttc):
            r["ttc"] = None if math.isnan(seconds) else float(seconds)

    rows = []
    for r in table:
        lidar, lateral = number(r["lidar_m"]), None
        if lidar is not None and camera:
            focal, centre = camera
            lateral = ((float(r["x1"]) + float(r["x2"])) / 2 - centre) * lidar / focal
        rows.append((ids[int(r["frame"])], int(r["id"]), r["class"], float(r["score"]),
                     number(r["camera_m"]), lidar, lateral, r["ttc"]))
    db.executemany("INSERT INTO objects VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
    db.commit()
    return len(rows)
