"""Build the search index: a database, and CLIP vectors for every frame.

python build_index.py --kitti PATH/TO/2011_09_26 --tracks PATH/TO/PROJECT1/outputs
Both options take several folders.
Add --no-embeddings to skip the AI model.
"""
import argparse
import time
from pathlib import Path

import numpy as np

from src.database import add_drive, add_objects, create
from src.kitti import drive_number, find_drives, read_camera


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kitti", required=True, nargs="+", help="folders that contain the '_sync' drives")
    parser.add_argument("--tracks", nargs="+", default=[], help="folders with Project 1's tracks_<drive>.csv")
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--no-embeddings", action="store_true")
    args = parser.parse_args()

    out = Path(args.out)
    db = create(out / "index.db")
    for drive_dir in [d for folder in args.kitti for d in find_drives(folder)]:
        drive = drive_number(drive_dir)
        frames = add_drive(db, drive_dir)
        tables = [t for folder in args.tracks if (t := Path(folder) / f"tracks_{drive}.csv").exists()]
        camera = read_camera(drive_dir.parent)
        objects = f"{add_objects(db, drive, tables[0], camera)} objects" if tables else "no tracks CSV"
        print(f"Drive {drive}: {frames} frames, {objects}")
    print(db.execute("SELECT COUNT(*) FROM clips").fetchone()[0], "clips")

    # Old vectors would not match the new frame ids.
    for name in ("embeddings.npy", "tiles.npy"):
        (out / name).unlink(missing_ok=True)
    if not args.no_embeddings:
        from src.encoder import Encoder
        encoder = Encoder()
        paths = [r["path"] for r in db.execute("SELECT path FROM frames ORDER BY id")]
        print(f"Embedding {len(paths)} frames on {encoder.device}...")
        for name, encode in (("embeddings.npy", encoder.images), ("tiles.npy", encoder.tiles)):
            start = time.perf_counter()
            array = encode(paths)
            np.save(out / name, array)
            print(f"Saved {name} {array.shape} in {time.perf_counter() - start:.0f} s")
    db.close()


if __name__ == "__main__":
    main()
