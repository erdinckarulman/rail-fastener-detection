# Rail Fastener Defect Detection

<img src="results/system_animation.webp" alt="System animation" width="100%">

*Concept animation of the intended workflow, not model output. The acoustic signal and the distances are illustrative.*

A drone system that flies along a railway, finds the clips that hold the rails, and flags the ones that are missing.

<img src="results/system_demo.webp" alt="Demo: the front camera follows the track, the ground camera finds the fasteners and flags an empty seat, and Xception confirms on the close-up that the clip is missing" width="100%">

*All three models on one simulated flight ([`run_system.ipynb`](run_system.ipynb)). Every outline, box and probability is real model output, and so are the stage changes. The flight is not: the front view is a real drone video ([Pexels 13523267](https://www.pexels.com/video/13523267/), Pexels License) with an AI-generated descent, and the ground view is AI-generated (Seedance 2.5) with one clip removed by editing. The drone does not actually react to the models.*

## System overview

Started in 2024 as an Xception clip classifier; in 2026 its data leakage was fixed and the two YOLO camera models and the full workflow were added. Target onboard computer: NVIDIA Jetson Orin NX 16 GB (not yet tested on it).

<img src="results/system_flow.svg" alt="Workflow: 1 acoustic system flags a section to ±100 m, 2 front camera keeps the drone over the track, 3 ground camera finds every clip and flags empty seats, 4 the drone descends for a close-up, 5 Xception decides whether the clip is missing, 6 human inspection" width="100%">

The three models and their test results:

| Model | Job | Test result |
|---|---|---|
| Front camera, YOLO26s-seg | Outlines the tracks and gives the offset and angle to steer by | 94% of reported tracks correct, 78% of all tracks found |
| Ground camera, YOLO26s-seg | Finds the clips in 4K frames and flags seats where a clip should be | 95% of clips found, 98% of detections correct, on two railways it never saw |
| Close-up, Xception | Decides whether the clip in one seat is missing | 88 of 89 missing clips found, none of 122 intact clips flagged |

## Model outputs

**Front camera: rail following**

<img src="results/front_camera_examples.jpg" alt="Front camera model output on three photos: one track, a track with a train, and two tracks in a curve" width="100%">

*Model output on three validation photos. Blue: track with its centre line, turquoise: train. Tracks are lettered from left to right, and the number is the confidence of the model. Photos from Wikimedia Commons, cropped and drawn on: [Ashish.upadhyay371](https://commons.wikimedia.org/wiki/File:Balotra_City_View_form_Railway_Over_bridge_at_By_Pass.jpg) (CC BY-SA 3.0), [Maurice Pullin](https://commons.wikimedia.org/wiki/File:Looking_west_from_Brook_Road_railway_bridge_-_geograph.org.uk_-_905916.jpg) and [Mat Fascione](https://commons.wikimedia.org/wiki/File:Looking_north_along_the_Midland_Main_Line_-_geograph.org.uk_-_4391036.jpg) (both CC BY-SA 2.0).*

**Ground camera: fastener finding**

<img src="results/ground_camera_examples.jpg" alt="Ground camera model output on three railways, with a green box around every clip that was found" width="100%">

*Model output on three railways that were not used for training, cut out of the 4K frames. Every green box is a clip the model found, with its confidence. Videos: [Pexels 13914669](https://www.pexels.com/video/13914669/) (validation), [12991072](https://www.pexels.com/video/12991072/) and [13682353](https://www.pexels.com/video/13682353/) (test), Pexels License.*

**Close-up: clip confirmation**

<img src="results/clip_confirmation_examples.jpg" alt="Xception output on three clip seats: a missing clip with probability 1.00, and two intact clips with probability 0.09 and 0.00" width="100%">

*Three correct decisions on photos from other sources than the training data: a real missing clip and an intact one from drone frames ([UAV-RSOD](https://doi.org/10.5281/zenodo.12606374), Rampriya et al., CC BY 4.0), and an intact clip from a photo by [Falk2](https://commons.wikimedia.org/wiki/File:C01_258_Gleisrost_mit_Bockschwelle.jpg) (CC BY-SA 4.0), cropped. These are selected examples: on such photos the model also flags many intact clips.*

## Test results

**Front camera.** 251 photos, split so that photos by the same photographer or from the same video stay on one side (151 training, 50 validation, 50 test). Validation shows the mean of three seeds; the test set was scored once, with the seed 0 model. The test photos are harder (18 of 50 show three or more tracks), which is the likely reason for the lower test score.

<img src="results/front_camera_scores.png" alt="Rail-following scores. Validation: track mAP50 0.955, mAP50-95 0.718; train 0.994 and 0.688. Test: track precision 0.938, recall 0.781, mAP50 0.801, mAP50-95 0.501; train 0.872, 0.667, 0.727 and 0.486." width="100%">

**Ground camera.** Scored end to end on 4K frames: one validation video and two test videos of railways the model never saw. A clip counts as found from 50% overlap with its label. Together, 301 of the 317 test clips are found, with 6 false alarms.

<img src="results/ground_camera_scores.png" alt="Clip precision, clip recall and track overlap. Validation video: 0.908, 0.952, 0.952. Test video 12991072: 0.968, 0.968, 0.957. Test video 13682353: 0.993, 0.932, 0.893." width="100%">

**Close-up.** Each of the 211 clip seats is tested once with grouped five-fold cross-validation, by a model that never saw photos of that place, and with three seeds.

<img src="results/xception_scores.png" alt="Clip confirmation test scores, mean of three seeds: precision 1.000, recall 0.989, F1 0.994, PR-AUC 0.999. Confusion matrix over all seeds: 264 of 267 missing clips found, none of 366 intact clips flagged by mistake." width="100%">

The scores behind the charts are in [`results/`](results); `plot_results.ipynb` draws them.

## The data sets

No usable public data existed for two of the three models, so their data sets were built for this project.

- **Front camera: 251 photos, collected by hand.** Freely licensed photos and drone video frames were collected from Wikimedia Commons, Flickr and free videos; every photo's source is in [`data/front/sources`](data/front/sources). The first photos were outlined by hand in Roboflow; for the rest, SAM 2.1 drafted the outlines, which were then reviewed and corrected: 465 tracks and 47 trains in total.
- **Ground camera: 125 images, 4,201 clips.** Frames were picked by hand from 25 free 4K drone videos that look straight down, about one every five seconds, and completed with 11 photos of other railways and 10 frames of the UAV-RSOD data set. The clip boxes were placed semi-automatically from the rails and sleepers; the validation and test labels use no model predictions.
- **Close-up: 211 clip seats in 155 photos.** The Kaggle data labels a whole photo as "defective", although such a photo often shows an intact clip next to the missing one. The labels were changed to one per clip seat (89 missing, 122 intact), which is the decision the drone actually has to make.

## Main challenges and limits

**Data leakage in the original classifier.** The first version of the close-up stage (2024) was built on the published [ECARRNet](https://doi.org/10.3390/ai5020024) notebook and scored very high, but augmented copies of the same photo were in both training and test. The 2026 rebuild keeps the model and training settings, but splits only original photos, keeps photos of the same place in one group (taken within 30 seconds, or matched with SIFT keypoints and a RANSAC homography), and tests every clip seat once with grouped five-fold cross-validation over three seeds.

**Small objects in 4K frames.** A clip is about 40 px wide in a 4K frame, but only 13 px once the frame is shrunk to the model's 1280 px input. Detection is therefore coarse-to-fine: the track is found in a shrunken copy, and the clips in full-resolution strips cut along it.

**Detecting something that is absent.** A missing clip has no box to detect. The search uses the regular pattern of four clips per sleeper instead, and a seat is flagged only when it is empty in nearly every frame it is seen in, so a single blurred frame does not raise an alarm.

**A stable steering signal.** A partly missing track mask tilted a least-squares centre line, and single-frame readings jittered. A median-of-slopes fit and a Kalman filter with Mahalanobis gating reduced the frame-to-frame change of the angle from 0.30 to 0.04 degrees.

**Diverging training on small batches.** With a batch of 4, the Ultralytics defaults start the bias learning rate at 0.1, and training ended in NaN. AdamW with a lower learning rate, no bias warm-up and the nominal batch size set to the real one made it stable.

**Small data sets.** The models were trained on 151 photos (front camera), 118 images (ground camera) and 211 clip seats (close-up). All three start from pretrained weights (COCO for YOLO, ImageNet for Xception), and the classifier is trained with augmentation, including gray crops so that it does not rely on the blue paint of intact clips. The test sets are small as well (50 photos, four 4K frames, 211 seats), so the scores are a first estimate: the front camera and the classifier were trained with three seeds to show the spread, and every threshold was chosen on validation data, never on the test.

**Close-up model on other railways (open).** The classifier works on photos like its training data, which come from one data set taken with a phone from close by. On drone frames and photos of other railways it flags many intact clips, so it needs close-ups and training photos from more railways.

**Empty holders that look like clips (open).** A second label check found 29 empty seats where the iron holder is still in place, labelled as clips by mistake. The labels are corrected, but the model still calls these holders clips: 15 training examples are not enough, and more real examples are needed.

**No field test yet (open).** The three models run together only on recorded video. They do not control a flight, the acoustic system is not linked to the drone, and nothing has been tested with a real drone.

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

Code: MIT. Ultralytics YOLO is licensed under AGPL-3.0, and so are the YOLO weights in `models/`. The photos keep their own licenses.
