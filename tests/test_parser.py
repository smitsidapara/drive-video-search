import pytest
from pydantic import ValidationError

from src.query_parser import ParsedQuery, find_class, parse_with_model, parse_with_regex


def test_regex_splits_text_and_distance():
    assert parse_with_regex("cyclist closer than 10 m") == ParsedQuery(
        text="cyclist", object_class="bicycle", max_distance=10, max_ttc=None)


def test_regex_finds_ttc():
    parsed = parse_with_regex("truck with TTC below 3 s")
    assert (parsed.text, parsed.max_ttc, parsed.max_distance) == ("truck", 3, None)


def test_plain_text_stays_whole():
    assert parse_with_regex("a wide road").text == "a wide road"


def test_class_words_are_whole_words():
    assert find_class("a person carrying a carton") == "person"
    assert find_class("scarce trees") is None


class FakeModel:
    def __init__(self, answer):
        self.answer = answer

    def complete(self, sentence):
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def test_valid_model_answer_is_used():
    answer = '{"text": "a cyclist", "object_class": "bicycle", "max_distance": 10, "max_ttc": null}'
    parsed, ok = parse_with_model("cyclist closer than 10 m", FakeModel(answer))
    assert ok and parsed.max_distance == 10


@pytest.mark.parametrize("answer", [
    "not json", '{"text": "a"}', ConnectionRefusedError(),
    '{"text": "a", "object_class": "dragon", "max_distance": null, "max_ttc": null}',
    '{"text": "a", "object_class": null, "max_distance": -5, "max_ttc": null}'])
def test_bad_model_answer_falls_back_to_the_sentence(answer):
    parsed, ok = parse_with_model("a cyclist", FakeModel(answer))
    assert not ok and parsed.text == "a cyclist" and parsed.max_distance is None


def test_unknown_fields_are_rejected():
    with pytest.raises(ValidationError):
        ParsedQuery(text="a", object_class=None, max_distance=None, max_ttc=None, colour="red")
