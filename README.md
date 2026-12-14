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
- [ ] Rail following: score on the test set and document the results
- [x] Fastener finding: label fasteners in the belly-camera frames and train the model
- [ ] Fastener finding: score on the test set, add suspicion ranking
- [ ] Connect the stages and build a demo

## Data

| Model | Source | Content | License |
|---|---|---|---|
| Fastener finding | [UAV-RSOD](https://zenodo.org/records/12606374) (Rampriya et al., *Scientific Data* 2024, [doi:10.1038/s41597-024-03952-3](https://doi.org/10.1038/s41597-024-03952-3)) | 315 top-down drone frames over railway track | CC BY 4.0 |
| Rail following | Free drone videos ([Pexels 5486798](https://www.pexels.com/video/drone-footage-of-train-tracks-between-trees-5486798/), [Wikimedia "Aerial drone chase of a train"](https://commons.wikimedia.org/wiki/File:Aerial_drone_chase_of_a_train.webm), Flykit production) | 80 forward-looking frames along the track | Pexels License; CC BY 3.0 |

Video frames are not redistributed; the repository will contain the labels and a script that downloads the videos and extracts the frames.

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
