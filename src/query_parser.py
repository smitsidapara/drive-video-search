"""Turn one sentence into a text query plus measured limits.

"cyclist closer than 10 m" -> text "cyclist", object_class "bicycle", max_distance 10

Two parsers with the same result type: a regular expression, and a small local
language model behind an OpenAI-compatible server (LM Studio or Ollama).
"""
import json
import re
import urllib.request
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

CLASS_WORDS = {
    "bicycle": ["bicycle", "bicycles", "bike", "bikes", "cyclist", "cyclists"],
    "motorcycle": ["motorcycle", "motorcycles", "motorbike", "motorbikes"],
    "person": ["person", "people", "pedestrian", "pedestrians", "man", "woman", "child", "children"],
    "truck": ["truck", "trucks", "lorry", "lorries"],
    "bus": ["bus", "buses"],
    "car": ["car", "cars", "vehicle", "vehicles"],
}
NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
                "nine": 9, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30, "fifty": 50}


class ParsedQuery(BaseModel):
    """What a sentence asks for. Extra or badly typed fields are errors, not guesses."""
    model_config = ConfigDict(extra="forbid")

    text: str | None
    object_class: Literal["person", "bicycle", "car", "motorcycle", "bus", "truck"] | None
    max_distance: float | None = Field(gt=0)  # metres
    max_ttc: float | None = Field(gt=0)       # seconds


def find_class(sentence):
    """The first detector class that the sentence names, or None."""
    names = {word: name for name, words in CLASS_WORDS.items() for word in words}
    return next((names[w] for w in re.findall(r"[a-z]+", sentence.lower()) if w in names), None)


NUMBER = r"(\d+(?:\.\d+)?|" + "|".join(NUMBER_WORDS) + ")"
LIMIT = r"(?:closer than|nearer than|less than|no more than|at most|within|under|below|max|<)"
DISTANCE = re.compile(rf"(?:that is |is )?{LIMIT}\s*{NUMBER}\s*(?:metres|meters|metre|meter|m)\b(?: away| from us)?", re.I)
TTC = re.compile(rf"(?:and |with )?(?:an? )?(?:ttc|time to collision)\s*(?:of |is )?{LIMIT}\s*{NUMBER}\s*(?:seconds|second|s)\b", re.I)


def parse_with_regex(sentence):
    rest, limits = sentence, {}
    for name, pattern in (("max_ttc", TTC), ("max_distance", DISTANCE)):
        match = pattern.search(rest)
        limits[name] = None
        if match:
            number = match[1].lower()
            limits[name] = float(NUMBER_WORDS.get(number, number))
            rest = rest[:match.start()] + rest[match.end():]
    rest = re.sub(r"\s+", " ", rest).strip(" ,.")
    return ParsedQuery(text=rest or None, object_class=find_class(rest), **limits)


INSTRUCTIONS = """Split a search sentence about driving videos into fields.
text: what can be seen in the picture, in the user's words, without distances, times or phrases like "show me". null if nothing is described.
object_class: the road user it is about, one of person, bicycle, car, motorcycle, bus, truck, or null. A cyclist is a bicycle.
max_distance: the largest allowed distance in metres, or null.
max_ttc: the largest allowed time to collision in seconds, or null.
Example: "a dog near a bus closer than 40 m" -> {"text": "a dog near a bus", "object_class": "bus", "max_distance": 40, "max_ttc": null}"""


class LocalModel:
    def __init__(self, model, url="http://127.0.0.1:1234/v1", timeout=120):
        self.model, self.url, self.timeout = model, url, timeout

    def complete(self, sentence):
        """Raw answer. The server only lets the model write JSON that fits the schema."""
        schema = {"name": "query", "strict": True, "schema": ParsedQuery.model_json_schema()}
        body = {"model": self.model, "temperature": 0, "max_tokens": 2000,
                "messages": [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": sentence}],
                "response_format": {"type": "json_schema", "json_schema": schema}}
        request = urllib.request.Request(f"{self.url}/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.load(response)["choices"][0]["message"]["content"]


def parse_with_model(sentence, model):
    """Returns (query, ok). Falls back to the whole sentence as text if the answer is unusable."""
    try:
        return ParsedQuery.model_validate_json(model.complete(sentence)), True
    except (ValueError, KeyError, OSError):  # bad JSON or fields, odd reply, or no server
        return ParsedQuery(text=sentence, object_class=None, max_distance=None, max_ttc=None), False
