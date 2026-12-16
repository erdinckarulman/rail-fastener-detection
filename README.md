# Rail Fastener Defect Detection

<img src="results/system_animation.webp" alt="System animation" width="100%">

*Concept animation of the intended workflow, not model output. The acoustic signal and the distances are illustrative.*

A drone-based inspection system for railway fasteners: one model keeps the drone centred over the track, one finds the fasteners and flags empty clip seats, and one confirms on a close-up that the clip is missing.

## The three models

### 1. Front camera: rail following

<img src="results/front_camera_demo.webp" alt="Front camera demo" width="100%">

*Model output on a drone video it never saw during training. Tracks are lettered A, B, C from left to right; side tracks are sometimes cut short or missed. The white line is the track centre. `TRAIN AHEAD` appears when a train is close, that is, when its outline covers more than 6% of the image; the drone should then keep its distance. The flight itself is from the original video and is not controlled by the model. Video: [Pexels 14179365](https://www.pexels.com/video/14179365/) (Pexels License).*

The camera looks forward and down along the track, from take-off until the reported section. The model is YOLO26s-seg, a segmentation model: it returns the outline of each object, not just a box.

- **Finds:** every visible track and every train.
- **Gives:** the sideways offset and the angle of the track to follow, both computed from its outline. They are meant to keep the drone centred over the rails.
- **Trained on:** 151 photos at 960 px, because the far end of a track is too thin at the default 640 px.
- **Test result:** 94% of the tracks it reports are correct, and it finds 78% of all tracks ([details](#rail-following-front-camera)).

### 2. Belly camera: fastener finding

<img src="results/belly_camera_demo.webp" alt="Belly camera demo" width="100%">

*Drone descent video that the model never saw during training. Synthetic defect: six clips removed by editing, four of them are flagged. The Xception step is not run in this video. Video: [Pexels 4907960](https://www.pexels.com/video/4907960/) (Pexels License), reversed.*

The camera looks straight down at the reported section. This is a second YOLO26s-seg model, trained separately.

- **Finds:** the track and every fastener on it.
- **Gives:** a list of suspects. Clips sit at regular intervals along the rail, so a seat where no fastener is found is flagged.
- **Trained on:** 230 drone frames and 274 top-down images of a single rail, at 1280 px, because a fastener is only 45 to 70 px wide in a 1920 px drone frame.
- **Test result:** it finds 98% of the fasteners in the drone frames, and it never mistook one of the 20 empty seats in the single-rail images for a fastener ([details](#fastener-finding-belly-camera)).

### 3. Close-up: clip confirmation

The drone descends over each flagged seat and takes a close-up. Xception, an image classifier, makes the final decision. There is no demo, because its photos may not be redistributed and it has not been run on drone footage yet.

- **Decides:** whether the clip in one seat is missing or present. Missing clips go to human inspection.
- **Trained and tested on:** 211 clip seats cropped from 155 phone photos, with every seat tested by a model that never saw it. Some crops are turned gray during training, so that the model learns the shape of the clip and not only its blue paint.
- **Test result:** it finds 97% of the missing clips, with 1.4% false alarms, averaged over three training runs ([details](#clip-confirmation-xception)).

## How the system works

This is a research and development project. It began in 2024 during my internship at a railway inspection company, with the clip confirmation stage: an Xception classifier based on the published notebook of [ECARRNet](https://doi.org/10.3390/ai5020024) (Eunus et al.). In 2026 I added the two YOLO models, retrained the classifier on single clip seats, and extended the idea into an end-to-end inspection workflow, from the acoustic trigger to the final decision.

```mermaid
flowchart LR
    A[Acoustic resonance system<br/>flags a section, ±100 m] --> B[Drone leaves its station]
    B --> C[Front camera:<br/>rail-following model<br/>keeps the drone over the track<br/>up to the section]
    C --> D[Belly camera:<br/>YOLO finds every fastener<br/>and flags missing ones]
    D --> E[Drone descends for<br/>a close-up of each suspect]
    E --> F[Xception:<br/>is the clip missing?]
    F --> G[Flag for<br/>human inspection]
```

The trigger comes from two acoustic units about 1 km apart, which send sound through the rail to each other, in both directions. Where the signal differs from normal, the system reports a possible fault, with its position known to within about ±100 m.

**Not done yet:** the acoustic system is not linked to the drone, and nothing has been tested in the field with a real drone. The three models were trained and tested separately, on photos and videos, and do not run as one pipeline yet.

## Project status

- [x] Collect and clean data for all models
- [x] Rail following: label the tracks in the front-camera photos and train the model
- [x] Rail following: train YOLO26 with three seeds and score it on the test set
- [x] Fastener finding: label fasteners in the belly-camera frames and train the model
- [x] Fastener finding: add a second data set, train YOLO26 and score it on the test set
- [x] Clip confirmation: label the photos per clip seat, train Xception and test it with five-fold cross-validation
- [ ] Connect the stages and build a demo
- [ ] Link the acoustic system to the drone
- [ ] Test in the field with a real drone

## Results

The charts are drawn by `plot_results.ipynb` from the scores saved in `results/`. For the two YOLO models they are mask scores. Precision is the share of detections that are correct and recall the share of objects that are found. mAP50 combines both over all confidence levels and counts a mask as correct from 50% overlap; mAP50-95 averages this up to 95% overlap, so it also rewards exact outlines.

### Rail following (front camera)

251 photos, split so that photos by the same photographer and frames of the same video never cross between training, validation and test (151 / 50 / 50). The model is YOLO26s-seg, trained with three seeds. Validation shows the mean of the seeds, with one standard deviation as whisker. The seed 0 model (not the best seed) was then scored on the test set once.

<img src="results/front_camera_scores.png" alt="Rail-following scores. Validation: track mAP50 0.955, mAP50-95 0.718; train 0.994 and 0.688. Test: track precision 0.938, recall 0.781, mAP50 0.801, mAP50-95 0.501; train 0.872, 0.667, 0.727 and 0.486." width="100%">

The test score is lower than the validation score. The likely reason is that the test photos are harder: 18 of the 50 show three or more tracks (2 in validation), and more than half of them come from one photographer. With 50 photos the test score is also only a rough estimate.

### Fastener finding (belly camera)

One YOLO26s-seg model, trained on two data sets together: drone frames from one flight (UAV-RSOD, 230 / 35 / 35) and top-down images of a single rail (RFS-SRD, 274 / 92 / 96). The drone frames are split into contiguous blocks with a gap between them, because neighbouring frames are almost identical. RFS-SRD keeps the authors' split, where images that share a damage template stay together. The two are scored separately, so that an easy set cannot hide a problem on the other. The test set was scored once.

<img src="results/belly_camera_scores.png" alt="Fastener-finding test scores as precision, recall, mAP50, mAP50-95. Track in drone frames: 1.000, 0.973, 0.970, 0.809. Fastener in drone frames: 0.992, 0.984, 0.999, 0.625. Fastener in single-rail images: 1.000, 1.000, 1.000, 0.913." width="100%">

The number that matters most for finding missing clips: in the 20 test images with an empty clip seat, the model never mistook the empty seat for a fastener.

- **One flight, one test site.** All drone frames come from the same flight, and all RFS-SRD images from one test site. The scores show that the model works on track it knows, not that it works on any railway. RFS-SRD damage, including the empty seats, was made by image editing.
- **On new track it is weaker.** In the demo video, a different railway, the median fastener confidence drops from 0.80 (validation frames) to 0.60, and clips in deep shadow or far below the drone are missed.
- **Four of six.** In the demo, four of the six removed clips are flagged and no intact seat is. The other two only come into view during the close-up, for too few frames to decide.

### Clip confirmation (Xception)

The classifier judges one clip seat at a time: 211 seats in 155 photos are labelled, 89 with a missing clip and 122 with the clip in place (`clip_seats.csv`). Photos of the same place are kept together, and five-fold cross-validation tests every seat once, with a model that never saw that place. The decision threshold comes from the validation fold.

<img src="results/xception_scores.png" alt="Clip confirmation test scores, mean of three seeds: precision 0.981, recall 0.974, F1 0.977, PR-AUC 0.998. Confusion matrix over all seeds: 260 of 267 missing clips found, 5 of 366 intact clips flagged by mistake." width="100%">

The whiskers go from the worst to the best of three seeds. mAP does not apply here, because the model classifies a photo and does not locate anything; PR-AUC is the matching measure. On average 97% of the missing clips are found, with 1.4% false alarms.

- **Two clip types.** The photos of 14 November show one type, most others a second one. There were no false alarms among the 110 intact clips of 14 November. All of them fall on the 12 intact clips of the second type, which are too few to learn from.
- **Narrow margins.** Every mistake has a probability between 0.40 and 0.55, and correct answers are often not far from 0.5 either. Validation PR-AUC reaches 1.000 in every run, so it cannot tell a good epoch from a better one; a finer criterion such as validation loss would be the next thing to try. It was not changed after the test result was known.
- **Small and similar data.** All photos come from one data set, taken with a phone, not a drone.

## Data

| Model | Source | Content | License |
|---|---|---|---|
| Clip confirmation | [Railway Track Fault Detection](https://www.kaggle.com/datasets/salmaneunus/railway-track-fault-detection) (Eunus et al., *AI* 2024, [doi:10.3390/ai5020024](https://doi.org/10.3390/ai5020024)) | 155 phone photos from 2020, labelled per clip seat | © original authors; photos are not included here |
| Fastener finding | [UAV-RSOD](https://zenodo.org/records/12606374) (Rampriya et al., *Scientific Data* 2024, [doi:10.1038/s41597-024-03952-3](https://doi.org/10.1038/s41597-024-03952-3)) | 315 top-down drone frames over railway track | CC BY 4.0 |
| Fastener finding | RFS-SRD ([doi:10.57760/sciencedb.35426](https://doi.org/10.57760/sciencedb.35426)) | 462 of 500 top-down images of one rail; 38 with unsuitable boxes were left out | CC BY 4.0 |
| Rail following | Photos from Wikimedia Commons and Openverse (mostly Flickr), plus a few frames of free drone videos | 251 photos along the track, 465 track and 47 train outlines | Free licenses, different per photo |

The images are not redistributed.

### How the rail-following set was built

I found no ready-made data set of forward-looking views along a track, so this one was collected from the internet:

- **Sources:** 165 photos from Wikimedia Commons, 68 from Flickr (found through Openverse) and 18 frames from free drone videos. Only freely licensed images were used, and the author, license and link of every photo were recorded.
- **Segmentation:** every visible track and train is outlined with a polygon. The first photos were outlined by hand in Roboflow. For the later ones, SAM 2.1 (Segment Anything, large model) was used to draft masks. The outlines were then reviewed and corrected, and photos without a clean outline were dropped.
- **Known bias:** straight, simple scenes are over-represented. Many photos with switches, sharp curves or more than four tracks were left out, which probably contributes to the missed tracks in the test set.

## Troubleshooting

- **Ultralytics saves to `runs/detect/models/...` and `best.pt` is not found.** Ultralytics 8.4 nests a relative `project` path under `runs/detect/`. Pass an absolute path: `project=Path("models").resolve()`.
- **Training diverges: the class loss explodes and validation turns to NaN.** With a batch of 4, the Ultralytics defaults start the bias learning rate at 0.1 and update the weights only once every 16 batches. Set `optimizer="AdamW"`, `lr0=0.0005`, `warmup_bias_lr=0.0` and `nbs` equal to the batch size.
- **The track centre line zigzags.** A mask can consist of several pieces, and Ultralytics joins them into one polygon. Keep only the largest piece before computing the centre (`largest_piece` in `train_rail.ipynb`).
- **Training run as a script on Windows fails when the data loader starts.** Worker processes import the script again. Put the code under `if __name__ == "__main__":`.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# install torch + torchvision for your GPU: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

Training notebooks: `train_rail.ipynb` (rail following), `train_fastener.ipynb` (fastener finding), and `prepare_data.ipynb` followed by `train_xception.ipynb` (clip confirmation). `plot_results.ipynb` draws the result charts.

## License

Code: MIT. Ultralytics YOLO is licensed under AGPL-3.0. Dataset licenses are listed above.
