"""How often does each parser fill in every field correctly? Uses labels/sentences.json.

python evaluate_parser.py                             regular expression only
python evaluate_parser.py --model google/gemma-4-e4b  also a model served by LM Studio
"""
import argparse
import json
import re
import time
from pathlib import Path

from src.query_parser import LocalModel, ParsedQuery, parse_with_model, parse_with_regex

FIELDS = ["text", "object_class", "max_distance", "max_ttc"]


def same(field, got, expected):
    if field == "text" and got and expected:  # "Cyclist" and "a cyclist" are the same search
        clean = lambda t: re.sub(r"\b(a|an|the)\b|[^\w\s]", " ", t.lower()).split()
        return clean(got) == clean(expected)
    return got == expected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--url", default="http://127.0.0.1:1234/v1")
    args = parser.parse_args()

    examples = json.loads(Path("labels/sentences.json").read_text(encoding="utf-8"))
    parsers = {"Regular expression": lambda s: (parse_with_regex(s), True)}
    if args.model:
        model = LocalModel(args.model, args.url)
        parsers[args.model] = lambda s: parse_with_model(s, model)

    print("| Parser | All fields right | " + " | ".join(FIELDS) + " | Fallbacks | Median time |")
    print("|---|---|" + "---|" * (len(FIELDS) + 2))
    wrong = []
    for name, parse in parsers.items():
        right, all_right, fallbacks, times = dict.fromkeys(FIELDS, 0), 0, 0, []
        for example in examples:
            expected = ParsedQuery(**{f: example[f] for f in FIELDS})
            start = time.perf_counter()
            got, ok = parse(example["sentence"])
            times.append(time.perf_counter() - start)
            fallbacks += not ok
            correct = {f: same(f, getattr(got, f), getattr(expected, f)) for f in FIELDS}
            for f in FIELDS:
                right[f] += correct[f]
            all_right += all(correct.values())
            if not all(correct.values()):
                wrong.append(f"{name}: {example['sentence']!r} -> {got.model_dump()}")
        cells = [f"{all_right}/{len(examples)}", *(f"{right[f]}/{len(examples)}" for f in FIELDS), str(fallbacks),
                 f"{sorted(times)[len(times) // 2] * 1000:.1f} ms"]
        print(f"| {name} | " + " | ".join(cells) + " |", flush=True)
    print("\nWrong:", *wrong, sep="\n")


if __name__ == "__main__":
    main()
