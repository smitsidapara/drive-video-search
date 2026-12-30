import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import create_app, load_ranker


@pytest.fixture
def client(index_dir):
    return TestClient(create_app(index_dir))


def test_health(client):
    assert client.get("/healthz").json() == {"status": "ok", "frames": 50, "ranker": "RandomRanker"}


def test_measured_search(client):
    clips = client.get("/search/measured", params={"object_class": "car", "max_distance": 10}).json()["clips"]
    assert len(clips) == 1 and clips[0]["drive"] == "0005"


def test_text_search_returns_different_clips(client):
    clips = client.get("/search/text", params={"q": "a red car", "k": 3}).json()["clips"]
    assert len({c["clip_id"] for c in clips}) == 3


@pytest.mark.parametrize("url", ["/search/text", "/search/text?q=", "/search/text?q=a&k=0",
                                 "/search/measured?max_distance=-1", "/search/measured?sensor=radar"])
def test_bad_input_is_rejected(client, url):
    assert client.get(url).status_code == 422


def test_frame_image(client):
    assert client.get("/frames/0").headers["content-type"] == "image/png"
    assert client.get("/frames/999").status_code == 404


def test_page_loads(client):
    assert "Driving video search" in client.get("/").text


def test_clip_is_used_when_there_are_embeddings(index_dir):
    assert type(load_ranker(index_dir, 50)).__name__ == "RandomRanker"
    np.save(index_dir / "embeddings.npy", np.zeros((50, 2)))
    assert type(load_ranker(index_dir, 50, encoder=object())).__name__ == "ClipRanker"


def test_embeddings_from_another_index_are_rejected(index_dir):
    np.save(index_dir / "embeddings.npy", np.zeros((49, 2)))
    with pytest.raises(ValueError, match="build_index.py"):
        load_ranker(index_dir, 50, encoder=object())


def test_missing_index_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_index.py"):
        create_app(tmp_path)


def test_sentence_search_combines_text_and_distance(client):
    answer = client.get("/search/sentence", params={"q": "a car closer than 10 m"}).json()
    assert answer["understood"]["max_distance"] == 10
    assert [c["drive"] for c in answer["clips"]] == ["0005"]


def test_sentence_without_limits_is_a_text_search(client):
    assert len(client.get("/search/sentence", params={"q": "a car"}).json()["clips"]) == 3
