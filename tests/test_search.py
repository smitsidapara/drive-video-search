import numpy as np
import pytest

from PIL import Image

from src.database import add_drive, add_objects, connect, create
from src.encoder import cut_tiles
from src.kitti import find_drives, read_frames
from src.search import ClipRanker, DetectorRanker, RandomRanker, best_clips, combined_clips, measured_clips


@pytest.fixture
def db(index_dir):
    db = connect(index_dir / "index.db")
    yield db
    db.close()


def test_drive_is_cut_into_two_second_clips(kitti):
    frames = read_frames(kitti)
    assert frames[10][1] == pytest.approx(1.0)
    assert [sum(f[2] == clip for f in frames) for clip in range(3)] == [20, 20, 10]


def test_frame_ids_match_embedding_rows(db):
    ids = [r["id"] for r in db.execute("SELECT id FROM frames ORDER BY drive, frame")]
    assert ids == list(range(50))


def test_measured_search_gives_each_clip_once_at_its_nearest_object(db):
    clips = measured_clips(db, "car", max_distance=20)
    assert [(c["frame_id"], c["metres"]) for c in clips] == [(5, 8.0)]


def test_measured_search_can_use_the_camera(db):
    assert [c["metres"] for c in measured_clips(db, "car", 20, sensor="camera")] == [7.0, 9.0]


def test_measured_search_without_class_sorts_by_distance(db):
    assert [c["object_class"] for c in measured_clips(db)] == ["person", "car"]


def test_class_is_treated_as_text_not_sql(db):
    assert measured_clips(db, "car' OR '1'='1") == []


def test_a_clip_is_ranked_by_its_best_frame(db):
    scores = np.zeros(50)
    scores[[2, 3, 30]] = [0.5, 0.9, 0.7]
    clips = best_clips(db, scores, k=2)
    assert [c["frame_id"] for c in clips] == [3, 30]
    assert clips[0]["score"] == pytest.approx(0.9)


def test_random_baseline_is_repeatable_but_depends_on_the_query():
    ranker = RandomRanker(50)
    assert (ranker.scores("a") == ranker.scores("a")).all()
    assert (ranker.scores("a") != ranker.scores("b")).any()


class FakeEncoder:
    """Knows two sentences, so that the right ranking can be checked by hand."""

    def text(self, sentence):
        return np.array({"a cyclist": [1, 0], "a bus": [0, 1]}[sentence], dtype=np.float32)


def test_clip_ranker_gives_one_cosine_similarity_per_frame():
    # Frame 0 shows a bus, frame 1 a cyclist, frame 2 some of both, frame 3 the opposite of a cyclist.
    frames = np.array([[0, 1], [1, 0], [0.6, 0.8], [-1, 0]], dtype=np.float32)
    ranker = ClipRanker(frames, FakeEncoder())
    assert ranker.scores("a cyclist") == pytest.approx([0, 1, 0.6, -1])
    assert ranker.scores("a bus") == pytest.approx([1, 0, 0.8, 0])


def test_clip_ranker_finds_the_right_clip(db):
    frames = np.tile(np.array([0, 1], dtype=np.float32), (50, 1))
    frames[30] = [1, 0]  # only this frame shows a cyclist
    scores = ClipRanker(frames, FakeEncoder()).scores("a cyclist")
    assert best_clips(db, scores, k=1)[0]["frame_id"] == 30


def test_wrong_folder_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="_sync"):
        find_drives(tmp_path)


def test_a_frame_with_tiles_is_as_good_as_its_best_tile():
    tiles = np.array([[[0, 1], [0.6, 0.8]], [[0, 1], [0, 1]]], dtype=np.float32)
    assert ClipRanker(tiles, FakeEncoder()).scores("a cyclist") == pytest.approx([0.6, 0])


def test_tiles_cover_the_whole_image():
    tiles = cut_tiles(Image.linear_gradient("L").resize((1242, 375)))
    assert [t.size for t in tiles] == [(375, 375)] * 5
    marked = Image.new("L", (1242, 375))
    marked.putpixel((0, 0), 255)
    marked.putpixel((1241, 374), 255)
    assert [t.getextrema()[1] for t in cut_tiles(marked)] == [255, 0, 0, 0, 255]


def test_detector_ranker_uses_the_class_in_the_query(db):
    ranker = DetectorRanker(db, 50)
    assert np.argmax(ranker.scores("a pedestrian")) == 25
    assert ranker.scores("a tall tree").max() < 1e-5


def test_combined_search_filters_by_distance_and_ranks_by_text(db):
    scores = np.zeros(50)
    scores[[5, 25, 45]] = [0.1, 0.2, 0.9]  # frame 45 has no LiDAR distance
    assert [c["frame_id"] for c in combined_clips(db, scores, max_distance=10)] == [25, 5]
    assert [c["frame_id"] for c in combined_clips(db, scores, "car", 10)] == [5]
    assert combined_clips(db, scores, "bus", 10) == []


def test_ttc_search_ignores_objects_beside_our_path(kitti, tmp_path):
    # Both cars start at 20 m and come 1 m closer per frame (10 m/s). Car 2 is 5 m to the right.
    lines = ["frame,time,id,class,score,x1,y1,x2,y2,camera_m,lidar_m"]
    for i in range(12):
        metres = 20 - i
        for track, side in ((1, 0), (2, 5)):
            x = 600 + 700 * side / metres
            lines.append(f"{i},{i / 10},{track},{'car' if track == 1 else 'truck'},0.9,{x},0,{x},9,,{metres}")
    table = tmp_path / "t.csv"
    table.write_text("\n".join(lines))
    db = create(tmp_path / "ttc.db")
    add_drive(db, kitti)
    add_objects(db, "0005", table, camera=(700, 600))
    clips = measured_clips(db, max_ttc=1.5)
    assert [c["object_class"] for c in clips] == ["car"]
    assert clips[0]["ttc"] == pytest.approx(0.9, abs=0.1)  # 9 m left at 10 m/s
    assert measured_clips(db, "truck", max_ttc=1.5) == []
    db.close()
