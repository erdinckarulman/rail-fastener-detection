# Rail Fastener Defect Detection

<img src="results/system_animation.webp" alt="System animation" width="100%">

*Concept animation of the intended workflow, not model output. The acoustic signal and the distances are illustrative.*

A drone system that flies along a railway, finds the clips that hold the rails, and flags the ones that are missing. Three models do the work: one keeps the drone over the track, one finds the clips, and one confirms a missing clip on a close-up.

<img src="results/system_demo.webp" alt="Demo: the front camera follows the track, the ground camera finds the fasteners and flags an empty seat, and Xception confirms on the close-up that the clip is missing" width="100%">

*All three models on one simulated flight ([`run_system.ipynb`](run_system.ipynb)). Every outline, box and probability is real model output, and so are the stage changes. The flight is not: the front view is a real drone video ([Pexels 13523267](https://www.pexels.com/video/13523267/)) (Pexels License) with an AI-generated descent, and the ground view is AI-generated (Seedance 2.5) with one clip removed by editing. The drone does not actually react to the models.*

## How it works

```mermaid
flowchart LR
    A[Acoustic system<br/>flags a section, ±100 m] --> B[Front camera:<br/>follow the track]
    B --> C[Ground camera:<br/>find every clip,<br/>flag empty seats]
    C --> D[Descend for<br/>a close-up]
    D --> E[Xception:<br/>is the clip missing?]
    E --> F[Human inspection]
```

An acoustic system on the rail reports a possible fault to within about ±100 m. The drone flies there and three models take over:

| Model | Job | Test result |
|---|---|---|
| Front camera, YOLO26s-seg | Outlines the tracks and gives the offset and angle to steer by | 94% of reported tracks correct, 78% of all tracks found |
| Ground camera, YOLO26s-seg | Finds the clips in 4K frames and flags seats where a clip should be | 95% of clips found, 98% of detections correct, on two railways it never saw |
| Close-up, Xception | Decides whether the clip in one seat is missing | 88 of 89 missing clips found, none of 122 intact clips flagged |

## Model outputs

**Front camera: rail following.** Outlines every track and train; the offset and angle of the nearest track steer the drone, smoothed by a Kalman filter.

<img src="results/front_camera_examples.jpg" alt="Front camera model output on three photos: one track, a track with a train, and two tracks in a curve" width="100%">

*Model output on three validation photos. Blue: track with its centre line, turquoise: train. Tracks are lettered from left to right, and the number is the confidence of the model. Photos from Wikimedia Commons, cropped and drawn on: [Ashish.upadhyay371](https://commons.wikimedia.org/wiki/File:Balotra_City_View_form_Railway_Over_bridge_at_By_Pass.jpg) (CC BY-SA 3.0), [Maurice Pullin](https://commons.wikimedia.org/wiki/File:Looking_west_from_Brook_Road_railway_bridge_-_geograph.org.uk_-_905916.jpg) and [Mat Fascione](https://commons.wikimedia.org/wiki/File:Looking_north_along_the_Midland_Main_Line_-_geograph.org.uk_-_4391036.jpg) (both CC BY-SA 2.0).*

**Ground camera: fastener finding.** Finds the track in a shrunken 4K frame, then every clip in full-resolution strips along it. Seats in the pattern without a clip are flagged.

<img src="results/ground_camera_examples.jpg" alt="Ground camera model output on three railways, with a green box around every clip that was found" width="100%">

*Model output on three railways that were not used for training, cut out of the 4K frames. Every green box is a clip the model found, with its confidence. Videos: [Pexels 13914669](https://www.pexels.com/video/13914669/) (validation), [12991072](https://www.pexels.com/video/12991072/) and [13682353](https://www.pexels.com/video/13682353/) (test), Pexels License.*

**Close-up: clip confirmation.** After the drone descends, Xception decides whether the clip in the flagged seat is missing.

<img src="results/clip_confirmation_examples.jpg" alt="Xception output on three clip seats: a missing clip with probability 1.00, and two intact clips with probability 0.09 and 0.00" width="100%">

*Three correct decisions on photos from other sources than the training data: a real missing clip and an intact one from drone frames ([UAV-RSOD](https://doi.org/10.5281/zenodo.12606374), Rampriya et al., CC BY 4.0), and an intact clip from a photo by [Falk2](https://commons.wikimedia.org/wiki/File:C01_258_Gleisrost_mit_Bockschwelle.jpg) (CC BY-SA 4.0), cropped. These are selected examples: on such photos the model also flags many intact clips.*

## The data sets

Two of the three models had no usable public data, so I built the data sets myself. This took more time than anything else in the project.

- **Front camera: 251 photos, collected by hand.** No data set of forward views along a track existed. I searched Wikimedia Commons, Flickr (through Openverse) and free drone videos, and picked 165 + 68 photos and 18 video frames. I kept only freely licensed images and recorded the author, license and link of every one ([`data/front/sources`](data/front/sources)). The first photos were outlined by hand in Roboflow; for the rest, SAM 2.1 drafted the outlines, which were then reviewed and corrected: 465 tracks and 47 trains in total. Photos without a clean outline were dropped.
- **Ground camera: 125 images, 4,201 clips.** There was no public set of top-down 4K drone frames with labelled clips either. I went through free 4K drone videos that look straight down and picked frames by hand, about one every five seconds, skipping frames that showed nothing new: 104 frames from 25 videos. I added 11 photos of other railways and 10 frames of the UAV-RSOD data set (only 10, because 309 of its 315 frames show the same 10–12 m of track). The clip boxes were placed semi-automatically from the rails and sleepers, and every training image was then checked twice on enlarged previews, which removed about 190 wrong boxes. The validation and test labels use no model predictions.
- **Close-up: 211 clip seats in 155 photos.** The Kaggle data labels a whole photo as "defective", although such a photo often shows an intact clip next to the missing one. The labels were changed to one per clip seat (89 missing, 122 intact), which is the decision the drone actually has to make.

## Main challenges

**Data leakage in the original classifier.** The first version of the close-up stage (2024) was built on the published [ECARRNet](https://doi.org/10.3390/ai5020024) notebook and scored very high, but augmented copies of the same photo were in both training and test. The 2026 rebuild keeps the model and training settings, but splits only original photos, keeps photos of the same place in one group (taken within 30 seconds, or matched with SIFT keypoints and a RANSAC homography), and tests every clip seat once with grouped five-fold cross-validation over three seeds.

**Small objects in 4K frames.** A clip is about 40 px wide in a 4K frame, but only 13 px once the frame is shrunk to the model's 1280 px input. Detection is therefore coarse-to-fine: the track is found in a shrunken copy, and the clips in full-resolution strips cut along it.

**Detecting something that is absent.** A missing clip has no box to detect. The search uses the regular pattern of four clips per sleeper instead, and a seat is flagged only when it is empty in nearly every frame it is seen in, so a single blurred frame does not raise an alarm.

**A stable steering signal.** A partly missing track mask tilted a least-squares centre line, and single-frame readings jittered. A median-of-slopes fit and a Kalman filter with Mahalanobis gating reduced the frame-to-frame change of the angle from 0.30 to 0.04 degrees.

**Diverging training on small batches.** With a batch of 4, the Ultralytics defaults start the bias learning rate at 0.1, and training ended in NaN. AdamW with a lower learning rate, no bias warm-up and the nominal batch size set to the real one made it stable.

**Reliable numbers from little data.** The test sets are small, so the front camera and the classifier were trained with three seeds and the spread is reported, and every threshold was chosen on validation data, never on the test. The ground camera threshold was kept after the test, even when corrected labels later favoured a different one on validation.

**Empty holders that look like clips (open).** A second label check found 29 empty seats where the iron holder is still in place, labelled as clips by mistake. The labels are corrected, but the model still calls these holders clips: 15 training examples are not enough, and more real examples are needed.

## Limits

- Nothing has been tested with a real drone, and the models do not control a flight.
- The close-up model works on photos like its training data, but flags many intact clips on other railways.
- Empty seats with the holder still in place are not flagged.
- The test sets are small (50 photos, four 4K frames, 211 seats), so the scores are a first estimate.

The scores behind these numbers are in [`results/`](results); `plot_results.ipynb` draws the charts.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# install torch + torchvision for your GPU: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

- `train_rail.ipynb`: front camera
- `train_fastener.ipynb`: ground camera
- `prepare_data.ipynb`, then `train_xception.ipynb`: close-up classifier
- `run_system.ipynb`: the three models as one workflow
- `plot_results.ipynb`: the result charts

The trained weights are in [`models/`](models): the front camera model with two extra seeds, the ground camera model, and one of the 15 Xception models (the other 14 are 1.3 GB together).

## Data, credits and license

The front-camera photos are in [`data/front`](data/front) with their outlines; each photo's author and license are in [`data/front/sources`](data/front/sources). The other images are not included: the Kaggle photos have no open license, and Pexels and Pixabay frames may not be shared as a collection. Their labels are in [`labels/`](labels).

Training data: [Railway Track Fault Detection](https://www.kaggle.com/datasets/salmaneunus/railway-track-fault-detection) (Eunus et al., Kaggle), [UAV-RSOD](https://doi.org/10.5281/zenodo.12606374) (Rampriya et al., CC BY 4.0), and free drone videos and photos from Pexels, Pixabay and Wikimedia Commons.

The pictures in [`results/`](results) are credited in their captions above.

Code: MIT. Ultralytics YOLO is licensed under AGPL-3.0, and so are the YOLO weights in `models/`. The photos keep their own licenses.
