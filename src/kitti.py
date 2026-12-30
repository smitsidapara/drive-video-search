"""Find frames in KITTI Raw drives and cut them into short clips."""
from datetime import datetime
from pathlib import Path

CLIP_SECONDS = 2.0


def find_drives(date_dir):
    """All '..._sync' folders with colour images, sorted by name."""
    drives = [d for d in sorted(Path(date_dir).glob("*_sync")) if (d / "image_02" / "data").is_dir()]
    if not drives:
        raise FileNotFoundError(f"No drives in {date_dir}. It must contain folders ending in '_sync'.")
    return drives


def drive_number(drive_dir):
    """'2011_09_26_drive_0005_sync' -> '0005', the name Project 1 uses for its CSVs."""
    return Path(drive_dir).name.split("_drive_")[-1].split("_")[0]


def read_camera(date_dir):
    """(focal length, image centre) in pixels, horizontally. None without a calibration file."""
    path = Path(date_dir) / "calib_cam_to_cam.txt"
    if not path.exists():
        return None
    line = next(l for l in path.read_text().splitlines() if l.startswith("P_rect_02:"))
    matrix = [float(v) for v in line.split()[1:]]  # 3 x 4, row by row
    return matrix[0], matrix[2]


def read_times(drive_dir):
    """Seconds since the first frame."""
    lines = (Path(drive_dir) / "image_02" / "timestamps.txt").read_text().split("\n")
    # KITTI writes nanoseconds, Python reads microseconds.
    stamps = [datetime.fromisoformat(line.strip()[:26]) for line in lines if line.strip()]
    return [(s - stamps[0]).total_seconds() for s in stamps]


def read_frames(drive_dir):
    """List of (frame number, time, clip number, image path)."""
    images = sorted((Path(drive_dir) / "image_02" / "data").glob("*.png"))
    times = read_times(drive_dir)
    # The file name is the frame number, which stays right even if an image is missing.
    return [(int(p.stem), times[int(p.stem)], int(times[int(p.stem)] // CLIP_SECONDS), str(p.resolve()))
            for p in images]
