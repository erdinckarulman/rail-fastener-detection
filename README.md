# Rail Fastener Defect Detection

A drone-based inspection system for railway fasteners: one model keeps the drone centred over the track, one finds and ranks the fasteners, and an **Xception** classifier decides from a close-up whether a fastener is defective.

> 🚧 Work in progress. This repository is being rebuilt; see [Project status](#project-status).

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
- [ ] Xception: train and evaluate on fastener close-ups
- [ ] Rail following: label the track in the front-camera frames, train and evaluate
- [ ] Fastener finding: label fasteners in the belly-camera frames, train, add suspicion ranking
- [ ] Connect the stages and build a demo

## Data

| Model | Source | Content | License |
|---|---|---|---|
| Xception | [Roboflow `railway-track_fastener_defcts1`](https://universe.roboflow.com/objectdetectiondeeplearning/railway-track_fastener_defcts1/dataset/12) v12 (2022) | Top-down photos of track with intact, broken and missing fastener boxes; each box becomes one close-up crop | CC BY 4.0 |
| Fastener finding | [UAV-RSOD](https://zenodo.org/records/12606374) (Rampriya et al., *Scientific Data* 2024, [doi:10.1038/s41597-024-03952-3](https://doi.org/10.1038/s41597-024-03952-3)) | 315 top-down drone frames over railway track | CC BY 4.0 |
| Rail following | Free drone videos ([Pexels 5486798](https://www.pexels.com/video/drone-footage-of-train-tracks-between-trees-5486798/), [Wikimedia "Aerial drone chase of a train"](https://commons.wikimedia.org/wiki/File:Aerial_drone_chase_of_a_train.webm), Flykit production) | 80 forward-looking frames along the track | Pexels License; CC BY 3.0 |

Video frames are not redistributed; the repository will contain the labels and a script that downloads the videos and extracts the frames.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# install torch + torchvision for your GPU: https://pytorch.org/get-started/locally/
pip install timm ultralytics scikit-learn pillow numpy

# put the Roboflow export in data/raw/roboflow, then build the Xception crops
python prepare_data.py
# open train_xception.ipynb and run all cells (needs an NVIDIA GPU)
```

| File | What it does |
|---|---|
| `prepare_data.py` | Cleans the Roboflow export and crops every fastener into `data/xception/` |
| `train_xception.ipynb` | Trains the Xception classifier, picks the threshold, saves to `models/xception.pt` |

## License

Code: MIT. Ultralytics YOLOv8 is licensed under AGPL-3.0. Dataset licenses are listed above.
