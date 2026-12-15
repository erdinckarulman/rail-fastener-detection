# Rail Fastener Defect Detection

A drone-based inspection system for railway fasteners: one model keeps the drone centred over the track, and one finds the fasteners and flags missing ones, so the drone can descend for a close-up.

> 🚧 Work in progress. This repository is being rebuilt; see [Project status](#project-status).

<img src="results/front_camera_demo.webp" alt="Front camera demo" width="100%">

*Rail-following model (YOLOv8s-seg) on a drone video it never saw during training. Every track is segmented and lettered A, B, C from left to right; the white line is the track centre used for steering. A detected train sets the `TRAIN AHEAD` flag. Video: [Pexels 14179365](https://www.pexels.com/video/14179365/) (Pexels License).*

<img src="results/belly_camera_demo.webp" alt="Belly camera demo" width="100%">

*Fastener-finding model (YOLOv8s-seg) on a drone descent video. Synthetic defect: six clips removed by editing. Video: [Pexels 4907960](https://www.pexels.com/video/4907960/) (Pexels License), reversed.*

## How the system works

The project started during my internship at a railway inspection company, as part of a drone-based inspection concept.

```mermaid
flowchart LR
    A[Acoustic resonance system<br/>flags a section, ±100 m] --> B[Drone flies to the section]
    B --> C[Front camera:<br/>rail-following model<br/>keeps the drone over the track]
    C --> D[Belly camera:<br/>YOLOv8 finds every fastener<br/>and flags missing ones]
    D --> E[Drone descends for<br/>a close-up of each suspect]
    E --> G[Flag for<br/>human inspection]
```

1. **Trigger:** an acoustic resonance system (the rail is struck and the echo is analysed) reports the approximate position of a fault, within about ±100 m.
2. **Rail following (front camera):** the camera looks forward and down along the track. A segmentation model finds the track, and its position and direction keep the drone centred over the rails.
3. **Fastener finding (belly camera):** the camera looks straight down. YOLOv8 finds every fastener, and each one gets a suspicion score based on how different it looks from the others in the section. The drone visits the most suspicious ones (for example 40 in a 200 m section).
4. **Close-up:** the drone descends over each flagged fastener and takes a close-up photo for human inspection.

The acoustic system and the flight control are outside the scope of this repository.

## Project status

- [x] Collect and clean data for both models
- [x] Rail following: label the tracks in the front-camera photos and train the model
- [x] Rail following: compare YOLOv8 with YOLO26 and score the better one on the test set
- [x] Fastener finding: label fasteners in the belly-camera frames and train the model
- [ ] Fastener finding: score on the test set, add suspicion ranking
- [ ] Connect the stages and build a demo

## Results

### Rail following (front camera)

251 photos, split so that photos by the same photographer and frames of the same video never cross between training, validation and test (151 / 50 / 50). YOLOv8s-seg and YOLO26s-seg were trained with the same split and settings, three seeds each. Validation, mask scores, mean ± standard deviation over the seeds:

| Model | Track mAP50 | Track mAP50-95 | Train mAP50 | Train mAP50-95 | Mean mAP50-95 |
|---|---|---|---|---|---|
| YOLOv8s-seg | 0.940 ± 0.012 | 0.689 ± 0.013 | 0.900 ± 0.060 | 0.684 ± 0.009 | 0.686 ± 0.003 |
| **YOLO26s-seg** | 0.955 ± 0.010 | 0.718 ± 0.006 | 0.994 ± 0.004 | 0.688 ± 0.002 | **0.703 ± 0.002** |
| YOLO26s-seg, NMS-free head | 0.944 ± 0.008 | 0.713 ± 0.004 | 0.991 ± 0.013 | 0.672 ± 0.025 | 0.693 ± 0.014 |

YOLO26s won on validation and was then scored on the test set once (seed 0, not the best seed):

| Model | Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| YOLO26s-seg | track | 0.94 | 0.78 | 0.80 | 0.50 |
| YOLO26s-seg | train | 0.87 | 0.67 | 0.73 | 0.49 |
| YOLOv8s-seg (earlier run) | track | 0.92 | 0.79 | 0.79 | 0.47 |
| YOLOv8s-seg (earlier run) | train | 0.79 | 0.58 | 0.68 | – |

On the test photos the gain is small, and one seed on 50 photos cannot prove it. Both models drop from validation to test for the same reason: 18 of the 50 test photos show three or more tracks (2 in validation), and more than half of them come from one photographer.

## Data

| Model | Source | Content | License |
|---|---|---|---|
| Fastener finding | [UAV-RSOD](https://zenodo.org/records/12606374) (Rampriya et al., *Scientific Data* 2024, [doi:10.1038/s41597-024-03952-3](https://doi.org/10.1038/s41597-024-03952-3)) | 315 top-down drone frames over railway track | CC BY 4.0 |
| Rail following | Photos from Wikimedia Commons and Openverse (mostly Flickr), plus a few frames of free drone videos | 251 photos along the track, 465 track and 47 train outlines | Free licenses, different per photo |

The images are not redistributed.

## Troubleshooting

- **Ultralytics saves to `runs/detect/models/...` and `best.pt` is not found.** Ultralytics 8.4 nests a relative `project` path under `runs/detect/`. Pass an absolute path: `project=Path("models").resolve()`.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# install torch + torchvision for your GPU: https://pytorch.org/get-started/locally/
pip install ultralytics
```

The training notebooks for both models will be added.

## License

Code: MIT. Ultralytics YOLOv8 is licensed under AGPL-3.0. Dataset licenses are listed above.
