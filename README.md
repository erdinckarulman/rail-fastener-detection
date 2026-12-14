# Rail Fastener Defect Detection

A drone-based inspection system for railway fasteners: one model keeps the drone centred over the track, one finds and ranks the fasteners, and an **Xception** classifier decides from a close-up whether a fastener is defective.

> 🚧 Work in progress. This repository is being rebuilt; see [Project status](#project-status).

<img src="results/front_camera_demo.webp" alt="Front camera demo" width="100%">

*Rail-following model (YOLOv8s-seg) on a drone video it never saw during training. Every track is segmented and lettered A, B, C from left to right; the white line is the track centre used for steering. A detected train sets the `TRAIN AHEAD` flag. Video: [Pexels 14179365](https://www.pexels.com/video/14179365/) (Pexels License).*

<img src="results/belly_camera_demo.webp" alt="Belly camera demo" width="100%">

*Fastener-finding model (YOLOv8s-seg, trained on UAV-RSOD) on a descent video from a different site. **The defect is synthetic:** the outer clips on six consecutive sleepers of the left rail were removed by video editing. Green boxes are the model's clip detections. Rail lines and sleeper rows are fitted to the detections on a common ground plane (frame-to-frame homographies), and a slot is marked `MISSING` when the model has seen it at least 10 times and found a clip in fewer than 15% of those views. These thresholds were set on this video. The blue band is the fitted rail band, not the model's own track mask, which is unreliable on this unseen site. At close range the clips are much larger than in training and the detector loses them; the close-up is Xception's job. Video: [Pexels 4907960](https://www.pexels.com/video/4907960/) (Pexels License), played in reverse and edited.*

## How the system works

The project started during my internship at a railway inspection company, as part of a drone-based inspection concept.

```mermaid
flowchart LR
    A[Acoustic resonance system<br/>flags a section, ±100 m] --> B[Drone flies to the section]
    B --> C[Front camera:<br/>rail-following model<br/>keeps the drone over the track]
    C --> D[Belly camera:<br/>YOLOv8 finds every fastener<br/>and ranks the most unusual]
    D --> E[Drone moves in on<br/>each suspect fastener]
    E --> F[Xception:<br/>defective or not?]
    F -- defective --> G[Flag for<br/>human inspection]
```

1. **Trigger:** an acoustic resonance system (the rail is struck and the echo is analysed) reports the approximate position of a fault, within about ±100 m.
2. **Rail following (front camera):** the camera looks forward and down along the track. A segmentation model finds the track, and its position and direction keep the drone centred over the rails.
3. **Fastener finding (belly camera):** the camera looks straight down. YOLOv8 finds every fastener, and each one gets a suspicion score based on how different it looks from the others in the section. The drone visits the most suspicious ones (for example 40 in a 200 m section).
4. **Decision (Xception):** the drone takes a close-up of each suspect, and the classifier decides whether it is defective. The YOLO models only do the legwork; the decision is made here. The target is **at least 95% recall on defective fasteners**.

The acoustic system and the flight control are outside the scope of this repository.

## Project status

- [x] Collect and clean data for all three models
- [x] Xception: train and evaluate on fastener close-ups
- [x] Rail following: label the tracks in the front-camera photos and train the model
- [ ] Rail following: score on the test set and document the results
- [x] Fastener finding: label fasteners in the belly-camera frames and train the model
- [ ] Fastener finding: score on the test set, add suspicion ranking
- [ ] Connect the stages and build a demo

## Data

| Model | Source | Content | License |
|---|---|---|---|
| Xception | [Roboflow `railway-track_fastener_defcts1`](https://universe.roboflow.com/objectdetectiondeeplearning/railway-track_fastener_defcts1/dataset/12) v12 (2022) | Top-down photos of track with intact, broken and missing fastener boxes; each box becomes one close-up crop | CC BY 4.0 |
| Fastener finding | [UAV-RSOD](https://zenodo.org/records/12606374) (Rampriya et al., *Scientific Data* 2024, [doi:10.1038/s41597-024-03952-3](https://doi.org/10.1038/s41597-024-03952-3)) | 315 top-down drone frames over railway track | CC BY 4.0 |
| Rail following | Free drone videos ([Pexels 5486798](https://www.pexels.com/video/drone-footage-of-train-tracks-between-trees-5486798/), [Wikimedia "Aerial drone chase of a train"](https://commons.wikimedia.org/wiki/File:Aerial_drone_chase_of_a_train.webm), Flykit production) | 80 forward-looking frames along the track | Pexels License; CC BY 3.0 |

Video frames are not redistributed; the repository will contain the labels and a script that downloads the videos and extracts the frames.

## Results: Xception

`prepare_data.ipynb` turns the Roboflow photos into 743 fastener crops (train 528, val 109, test 106). The decision threshold is chosen on `val` so that at least 95% of the defective fasteners are caught.

| Seed | val PR-AUC | val recall | val precision |
|---|---|---|---|
| 0 | 0.993 | 0.974 | 0.884 |
| 1 | 0.993 | 0.974 | 0.974 |
| 2 | 0.990 | 0.974 | 0.927 |

The test set was scored once, with the seed 2 model (the last one trained, not picked by its score):

| Test set | Defective found | False alarms on intact fasteners |
|---|---|---|
| **All 106 crops** (PR-AUC 0.979) | **38 of 40** (recall 0.950) | 13 of 66 (precision 0.745) |
| Main fastener type (e-clips) | 36 of 36 | 0 of 31 |
| Industrial camera (grayscale, other clip type) | 2 of 4 | 4 of 9 |
| Video frames (clip type not in the training set) | no defective crops | 9 of 26 |

All errors are on the two rare fastener types. The video frames come from one video, which the leakage-free split placed entirely in the test set, so the model never saw that clip type; the industrial camera images have only 16 defective crops in training. On the main type the model made no error. For an unknown fastener type it tends to raise an alarm, which costs a human a second look but does not hide a defect. The split and threshold were not changed after seeing these numbers.

Limits: the test set is small (40 defective crops), most defective crops show a missing clip and few a broken one, and the crops are small (median 145 px) because the source photos are 416 px.

## Troubleshooting

- **`RuntimeError: stack expects each tensor to be equal size` during validation.** Crops at the edge of a photo are not exactly square, and `transforms.Resize(size)` keeps the aspect ratio. Use `transforms.Resize((size, size))`.
- **Ultralytics saves to `runs/detect/models/...` and `best.pt` is not found.** Ultralytics 8.4 nests a relative `project` path under `runs/detect/`. Pass an absolute path: `project=Path("models").resolve()`.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# install torch + torchvision for your GPU: https://pytorch.org/get-started/locally/
pip install timm ultralytics scikit-learn pillow numpy

# 1. put the Roboflow export (YOLOv8 format) in data/raw/railway-track_fastener_defcts1
# 2. open prepare_data.ipynb and run all cells: builds the Xception crops in data/xception
# 3. open train_xception.ipynb and run all cells (needs an NVIDIA GPU)
```

| File | What it does |
|---|---|
| `prepare_data.ipynb` | Cleans the Roboflow export and crops every fastener into `data/xception/` |
| `train_xception.ipynb` | Trains the Xception classifier, picks the threshold, saves to `models/xception.pt` |

## License

Code: MIT. Ultralytics YOLOv8 is licensed under AGPL-3.0. Dataset licenses are listed above.
