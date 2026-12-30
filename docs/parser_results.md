Written from the output of `evaluate_parser.py` on the 30 sentences in `labels/sentences.json`.

| Parser | All fields right | text | object_class | max_distance | max_ttc | Fallbacks | Median time |
|---|---|---|---|---|---|---|---|
| Regular expression | 23/30 | 23/30 | 30/30 | 29/30 | 28/30 | 0 | 0.0 ms |
| google/gemma-4-e4b | 26/30 | 29/30 | 27/30 | 30/30 | 30/30 | 0 | 4551.0 ms |

Sentences with at least one wrong field:

- Regular expression: 'anything closer than 4 m' -> {'text': 'anything', 'object_class': None, 'max_distance': 4.0, 'max_ttc': None}
- Regular expression: 'show me a motorcycle' -> {'text': 'show me a motorcycle', 'object_class': 'motorcycle', 'max_distance': None, 'max_ttc': None}
- Regular expression: 'we would hit the car ahead in under 2 seconds' -> {'text': 'we would hit the car ahead in under 2 seconds', 'object_class': 'car', 'max_distance': None, 'max_ttc': None}
- Regular expression: 'less than 6 m to a cyclist' -> {'text': 'to a cyclist', 'object_class': 'bicycle', 'max_distance': 6.0, 'max_ttc': None}
- Regular expression: 'find clips where a pedestrian is closer than 7.5 m' -> {'text': 'find clips where a pedestrian', 'object_class': 'person', 'max_distance': 7.5, 'max_ttc': None}
- Regular expression: 'a parked truck closer than 1000 cm' -> {'text': 'a parked truck closer than 1000 cm', 'object_class': 'truck', 'max_distance': None, 'max_ttc': None}
- Regular expression: 'the vehicle in front brakes and time to collision drops below 1.5 s' -> {'text': 'the vehicle in front brakes and time to collision drops below 1.5 s', 'object_class': 'car', 'max_distance': None, 'max_ttc': None}
- google/gemma-4-e4b: 'a narrow street with parked cars' -> {'text': 'a narrow street with parked cars', 'object_class': None, 'max_distance': None, 'max_ttc': None}
- google/gemma-4-e4b: 'less than 6 m to a cyclist' -> {'text': None, 'object_class': 'bicycle', 'max_distance': 6.0, 'max_ttc': None}
- google/gemma-4-e4b: 'people waiting at a tram stop' -> {'text': 'people waiting at a tram stop', 'object_class': None, 'max_distance': None, 'max_ttc': None}
- google/gemma-4-e4b: 'the vehicle in front brakes and time to collision drops below 1.5 s' -> {'text': 'the vehicle in front brakes', 'object_class': None, 'max_distance': None, 'max_ttc': 1.5}
