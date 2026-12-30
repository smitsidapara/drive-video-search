import numpy as np
import pytest
from fastapi.testclient import TestClient

from evaluate import evaluate, report
from label_app import create_app
from src.database import connect
from src.labels import read_labels


@pytest.fixture
def folder(tmp_path):
    folder = tmp_path / "labels"
    folder.mkdir()
    (folder / "queries.csv").write_text("id,query\n1,a cyclist\n2,a bus\n")
    return folder


def test_labels_are_saved_and_read_back(index_dir, folder):
    client = TestClient(create_app(index_dir, folder))
    clip = client.get("/api/clips").json()["clips"][0]
    assert not clip["done"] and "score" not in clip
    assert client.post(f"/api/clips/{clip['id']}", json={"matches": ["a bus"]}).status_code == 200
    saved = client.get("/api/clips").json()["clips"][0]
    assert saved["done"] and saved["matches"] == ["a bus"]
    assert sorted(read_labels(folder / "labels.csv").values()) == [False, True]


def test_unknown_query_is_rejected(index_dir, folder):
    client = TestClient(create_app(index_dir, folder))
    assert client.post("/api/clips/1", json={"matches": ["a dragon"]}).status_code == 422


class Fixed:
    def scores(self, query):
        return np.arange(50.0)  # the last clip is best


def test_evaluation_of_a_known_ranking(index_dir):
    db = connect(index_dir / "index.db")
    labels = {("0005", clip, "a cyclist"): clip == 1 for clip in range(3)}
    rows = evaluate(db, {"Fixed": Fixed()}, ["a cyclist"], labels)
    assert rows[0]["clips"] == 1 and rows[0]["Fixed"][1] == pytest.approx(0.5)  # second place
    assert "| Fixed | 0.33 | 0.50 |" in report(rows, ["Random", "Fixed"], 3)
    with pytest.raises(SystemExit, match="missing"):
        evaluate(db, {}, ["a cyclist", "a bus"], labels)
    db.close()
