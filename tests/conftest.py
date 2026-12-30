"""A tiny fake KITTI drive, so that the tests run without the dataset."""
import pytest
from PIL import Image

from src.database import add_drive, add_objects, create


@pytest.fixture
def kitti(tmp_path):
    """5 s at 10 Hz: 50 frames, so clips of 20, 20 and 10 frames."""
    drive = tmp_path / "2011_09_26" / "2011_09_26_drive_0005_sync"
    (drive / "image_02" / "data").mkdir(parents=True)
    for i in range(50):
        Image.new("RGB", (124, 37), (i * 5, 0, 0)).save(drive / "image_02" / "data" / f"{i:010d}.png")
    stamps = [f"2011-09-26 13:02:{25 + i // 10:02d}.{i % 10}00000000" for i in range(50)]
    (drive / "image_02" / "timestamps.txt").write_text("\n".join(stamps) + "\n")
    return drive


@pytest.fixture
def index_dir(kitti, tmp_path):
    table = tmp_path / "tracks_0005.csv"
    table.write_text(
        "frame,time,id,class,score,x1,y1,x2,y2,camera_m,lidar_m,lidar_points,lidar_spread\n"
        "3,0.3,1,car,0.9,0,0,9,9,14.0,12.0,40,0.2\n"
        "5,0.5,1,car,0.9,0,0,9,9,9.0,8.0,40,0.2\n"
        "25,2.5,2,person,0.8,0,0,9,9,6.0,5.0,20,0.1\n"
        "45,4.5,3,car,0.9,0,0,9,9,7.0,,0,\n"        # seen by the camera only
        "46,4.6,4,car,0.2,0,0,9,9,2.0,2.0,9,0.1\n")  # detector was unsure
    out = tmp_path / "outputs"
    db = create(out / "index.db")
    assert add_drive(db, kitti) == 50
    assert add_objects(db, "0005", table) == 5
    db.close()
    return out
