# Driving Video Search

[![tests](https://github.com/smitsidapara/drive-video-search/actions/workflows/tests.yml/badge.svg)](https://github.com/smitsidapara/drive-video-search/actions/workflows/tests.yml)

Find moments in driving video by describing them ("a cyclist"), by measured values ("TTC below 3 s"), or both in one sentence: "cyclist closer than 10 m".

It builds on [monocular-adas-perception](https://github.com/smitsidapara/monocular-adas-perception), which detected road users in KITTI drives and measured their distance.

![Demo: three searches in the app, by description, by description and distance, and by time-to-collision](docs/demo.gif)

Real results from the app, with tiles switched on. The three searches were chosen as examples, so they do not show how good the search is on average.

## Results

### Understanding a sentence

Share of 30 test sentences where every field was right:

| Parser | All fields right | Median time per sentence |
|---|---|---|
| Regular expression | 23 of 30 | under 1 ms |
| Gemma 4 E4B, running locally | 26 of 30 | 4.6 s |

A difference of three sentences is too small to call the model clearly better, and it is far slower. The app therefore uses the regular expression unless a model is set. The model understood freer wording such as "we would hit the car ahead in under 2 seconds". All errors are listed in [docs/parser_results.md](docs/parser_results.md).

### Text search

The quality of the text search is **not measured yet**. The 20 queries are fixed and the labelling page is ready, but the 83 clips still have to be labelled by hand. `evaluate.py` then compares random guessing, detector labels, CLIP, and CLIP with tiles, and writes `docs/results.md`.

## How it works

1. **Clips:** drives are cut into 2 s clips. A clip is the unit for search, labels and metrics, because neighbouring frames look almost the same.
2. **Text search:** CLIP turns each frame and the sentence into vectors of length 1. Their dot product ranks the frames, and a clip is as good as its best frame.
3. **Tiles:** CLIP expects a square, so it sees only the middle 30% of a 1242 x 375 image. Five overlapping squares cover all of it, and the best one counts.
4. **Measured search:** SQLite holds the LiDAR distance and time-to-collision (TTC) of each detected object. TTC counts only objects within 1.5 m to each side of the camera's axis, so that most parked cars are left out.
5. **Combined search:** the limits filter, then the text score ranks what is left.
6. **One sentence:** a regular expression or a small local model splits the sentence into text, class, distance and TTC. Pydantic checks the model's answer. If it is invalid, the whole sentence becomes a text search.

## How search quality is measured

- 20 queries were fixed before looking at results. They cover objects, places and situations, and things CLIP is known to be bad at: counting, left and right, and "no".
- Every clip is labelled for every query, in random order and without seeing scores.
- **Precision@5:** how many of the first five clips match. **Average precision:** also rewards putting all matches near the top.
- Guessing is the mean of 2000 shuffles, because a single one can be lucky.

## Limitations

- **Small data:** 83 clips from 10 drives, two days, and one camera. One clip can change the numbers noticeably.
- **Daylight and good weather only,** so queries such as "night" or "rain" cannot be tested.
- **A score is not a probability.** Every text query returns something, even if nothing matches.
- **Measured search depends on the detector.** An object that YOLO misses or mislabels cannot be found by distance.
- **The path check for TTC assumes a straight road.**
- **The parser test is small,** and its sentences were written together with the regular expression. Other people's wording may be harder.

## Setup (Windows PowerShell, Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python -m pip install -r requirements.txt -r requirements-model.txt
.\.venv\Scripts\python -m pytest
```

The tests need neither PyTorch nor KITTI.

From [KITTI Raw](https://www.cvlibs.net/datasets/kitti/raw_data.php), download the "synced+rectified data" and the calibration of each date:
- 2011_09_26: drives 0005, 0009, 0011, 0015, into the first project's `data/`
- 2011_09_28: drives 0034, 0037, 0038, 0047, 0053, 0066, into this project's `data/`

The first project makes the object tables. For the new drives, run this in its folder:

```powershell
$here = "..\drive-video-search\data"
foreach ($d in "0034", "0037", "0038", "0047", "0053", "0066") {
  .\.venv\Scripts\python track_objects.py --drive "$here\2011_09_28\2011_09_28_drive_${d}_sync" --out "$here\tracks\tracks_$d.csv"
}
```

## Run

```powershell
$p1 = "..\monocular-adas-perception"
.\.venv\Scripts\python build_index.py --kitti "$p1\data\2011_09_26" data\2011_09_28 --tracks "$p1\outputs" data\tracks
.\.venv\Scripts\python -m uvicorn app:create_app --factory
```

Open http://127.0.0.1:8000 for the search page, or http://127.0.0.1:8000/docs for the API. Options such as tiles or a local model are environment variables, listed at the top of `app.py`.

```powershell
.\.venv\Scripts\python -m uvicorn label_app:create_app --factory --port 8001   # label the clips
.\.venv\Scripts\python evaluate.py                                             # table for text search
.\.venv\Scripts\python evaluate_parser.py --model google/gemma-4-e4b           # needs LM Studio's server
```

### Docker

The index stores image paths, so build it inside the container too. The image uses the CPU, which is slower for building but fine for searching.

```powershell
docker build -t drive-video-search .
$mounts = "-v", "${PWD}\data:/data", "-v", "${PWD}\outputs\docker:/app/outputs", "-v", "clip-weights:/root/.cache/huggingface"
docker run --rm $mounts drive-video-search python build_index.py --kitti /data/2011_09_28 --tracks /data/tracks
docker run --rm -p 8000:8000 $mounts drive-video-search
```

This indexes only the drives in this project's `data/`.

## Related projects

- [lidar-object-detection](https://github.com/smitsidapara/lidar-object-detection): finds objects in LiDAR scans with C++17 and ROS 2
- [monocular-adas-perception](https://github.com/smitsidapara/monocular-adas-perception): distance and time-to-collision from a single camera
- [aeb-test-bench](https://github.com/smitsidapara/aeb-test-bench): tests emergency braking with the measured camera errors

## Credits

Data, including the images in the demo: [KITTI Vision Benchmark Suite](https://www.cvlibs.net/datasets/kitti/) (Geiger et al., 2013), CC BY-NC-SA 3.0. Model: [CLIP ViT-B/32 trained on LAION-2B](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K) through OpenCLIP, MIT.

## License

The code is under [AGPL-3.0](LICENSE). KITTI data and the images made from it stay under the KITTI license above.
