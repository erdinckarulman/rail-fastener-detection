# Rail Fastener Defect Detection

<img src="results/system_animation.webp" alt="System animation" width="100%">

*Concept animation of the intended workflow, not model output. The acoustic signal and the distances are illustrative.*

A drone-based inspection system for railway fasteners: one model keeps the drone centred over the track, one finds the fasteners and flags empty clip seats, and one confirms on a close-up that the clip is missing.

## Demo

<img src="results/system_demo.webp" alt="Demo: the front camera follows the track, the ground camera finds the fasteners and flags an empty seat, and Xception confirms on the close-up that the clip is missing" width="100%">

*All three models on one simulated flight, run as one workflow by [`run_system.ipynb`](run_system.ipynb). Every outline, box and probability is real model output, and so are the stage changes: a seat is flagged once it was empty in nearly every frame, and Xception decides when that seat is seen from close by. Only the start of the ground camera is a fixed time, standing in for the position from GPS. The flight itself is not real: the drone slows down, stops and descends because the video was made that way, not because the workflow told it to. Front camera: a real drone video ([Pexels 13523267](https://www.pexels.com/video/13523267/), Pexels License) with edited speed for the first 16 seconds, then an AI-generated descent. Ground camera: AI-generated (Seedance 2.5), with one clip removed by editing. No model was trained on these videos. Xception is the one model of the 15 that is in this repository. The demo shows how the stages work together, not how accurate they are; for that, see the [results](#results) on real photos and videos.*

## The three models

### 1. Front camera: rail following

<img src="results/front_camera_examples.jpg" alt="Front camera model output on three photos: one track, a track with a train, and two tracks in a curve" width="100%">

*Model output on three validation photos. Blue: track with its centre line, turquoise: train. Tracks are lettered from left to right, and the number is the confidence of the model. Photos from Wikimedia Commons, cropped and drawn on: [Ashish.upadhyay371](https://commons.wikimedia.org/wiki/File:Balotra_City_View_form_Railway_Over_bridge_at_By_Pass.jpg) (CC BY-SA 3.0), [Maurice Pullin](https://commons.wikimedia.org/wiki/File:Looking_west_from_Brook_Road_railway_bridge_-_geograph.org.uk_-_905916.jpg) and [Mat Fascione](https://commons.wikimedia.org/wiki/File:Looking_north_along_the_Midland_Main_Line_-_geograph.org.uk_-_4391036.jpg) (both CC BY-SA 2.0).*

The camera looks forward and down along the track, from take-off until the reported section. The model is YOLO26s-seg, a segmentation model: it returns the outline of each object, not just a box.

- **Finds:** every visible track and every train. A train counts as close when its outline covers more than 6% of the image; the drone should then keep its distance.
- **Gives:** the sideways offset and the angle of the track to follow, both computed from its outline. A Kalman filter smooths them from frame to frame. They are meant to keep the drone centred over the rails.
- **Trained on:** 151 photos at 960 px, because the far end of a track is too thin at the default 640 px.
- **Test result:** 94% of the tracks it reports are correct, and it finds 78% of all tracks ([details](#rail-following-front-camera)).

### 2. Ground camera: fastener finding

<img src="results/ground_camera_examples.jpg" alt="Ground camera model output on three railways, with a green box around every clip that was found" width="100%">

*Model output on three railways that were not used for training, cut out of the 4K frames. Every green box is a clip the model found, with its confidence. Videos: [Pexels 13914669](https://www.pexels.com/video/13914669/) (validation), [12991072](https://www.pexels.com/video/12991072/) and [13682353](https://www.pexels.com/video/13682353/) (test), Pexels License.*

The camera looks straight down at the reported section. This is a second YOLO26s-seg model, trained separately.

- **Finds:** the track and the spring clips that hold the rails.
- **Gives:** a list of suspects. Clips form a regular pattern, four on every sleeper, so a seat where no clip is found is flagged.
- **How:** coarse-to-fine. The track is found in a shrunken copy of the 4K frame, the clips in full-resolution strips cut along that track.
- **Trained on:** 118 labelled images with 3,718 clips: 97 frames from 22 drone videos, 11 photos and 10 frames of the UAV-RSOD data set.
- **Test result:** on two railways it never saw, it finds 95% of the clips, and 98% of its detections are correct ([details](#fastener-finding-ground-camera)).
- **Known problem:** it still mistakes real empty seats for clips when the iron holder of the clip is left in place ([details](#fastener-finding-ground-camera)).

### 3. Close-up: clip confirmation

<img src="results/clip_confirmation_examples.jpg" alt="Xception output on three clip seats: a missing clip with probability 1.00, and two intact clips with probability 0.09 and 0.00" width="100%">

*Three correct decisions on photos from other sources than the training data: a real missing clip and an intact one from drone frames ([UAV-RSOD](https://doi.org/10.5281/zenodo.12606374), Rampriya et al., CC BY 4.0), and an intact clip from a photo by [Falk2](https://commons.wikimedia.org/wiki/File:C01_258_Gleisrost_mit_Bockschwelle.jpg) (CC BY-SA 4.0), cropped. These are selected examples: on such photos the model also flags many intact clips ([details](#clip-confirmation-xception)).*

The drone descends over each flagged seat and takes a close-up. Xception, an image classifier, makes the final decision.

- **Decides:** whether the clip in one seat is missing or present. Missing clips go to human inspection.
- **Trained and tested on:** 211 clip seats cropped from 155 phone photos, with every seat tested by a model that never saw it. Some crops are turned gray during training, so that the model learns the shape of the clip and not only its blue paint.
- **Test result:** it finds 99% of the missing clips, with no false alarms among 122 intact ones, in each of three training runs ([details](#clip-confirmation-xception)). This holds for photos like these. On other railways there are many false alarms.
- **Background:** I developed this stage in spring 2024 with the published code of [ECARRNet](https://doi.org/10.3390/ai5020024) on the Kaggle data set from 2020. In 2026 I ported it to PyTorch and fixed the data leakage in that code ([what changed](#what-changed-since-the-2024-version)).

## How the system works

This is a research and development project. It began in 2024 with a clip classifier. In 2026 I fixed the data leakage in that classifier, added the two camera models and designed the workflow around them, from the acoustic trigger to the final decision.

```mermaid
flowchart LR
    A[Acoustic resonance system<br/>flags a section, ±100 m] --> B[Drone leaves its station]
    B --> C[Front camera:<br/>rail-following model<br/>keeps the drone over the track<br/>up to the section]
    C --> D[Ground camera:<br/>YOLO finds every fastener<br/>and flags missing ones]
    D --> E[Drone descends for<br/>a close-up of each suspect]
    E --> F[Xception:<br/>is the clip missing?]
    F --> G[Flag for<br/>human inspection]
```

The trigger comes from two acoustic units about 1 km apart, which send sound through the rail to each other, in both directions. Where the signal differs from normal, the system reports a possible fault, with its position known to within about ±100 m.

**Not done yet:** the acoustic system is not linked to the drone, and nothing has been tested in the field with a real drone. The three models were trained and tested separately. [`run_system.ipynb`](run_system.ipynb) joins them into one workflow and saves the steering signal and the state of the search for every frame (`results/system_run.csv`), but only on a prepared video: it does not control a drone.

## Methods

| Method | Used for | Why |
|---|---|---|
| **Coarse-to-fine detection** | Ground camera | A clip is about 40 px wide in a 4K frame, but only about 13 px after shrinking the frame to 1280 x 720. The model first finds the track in the small frame. Strips along the track are then cut from the 4K frame at full resolution, and the same model finds the fasteners there. This keeps the detail without processing the whole 4K frame. |
| **Instance segmentation** | Front and ground camera | The outline of a track gives its centre line, its angle and the area to search for fasteners. A box around a slanted track would not. |
| **Pattern-based search for missing parts** | Empty clip seats | The model can only report what it sees. The regular grid of rails and sleepers shows where a clip should be, so its absence can be noticed. No sleeper lies at an exact right angle to the rails, so the flagged spot is then moved onto the sleeper: concrete is smooth and ballast is rough, so it is the strip with the weakest image gradients. |
| **Robust line fitting** (Siegel repeated medians) | Steering angle | When part of a mask is missing, a least-squares line tilts. A median of slopes barely moves. |
| **Kalman filter** with gating | Steering signal over time | Single frames jitter and sometimes miss the track. The filter predicts the next reading, corrects itself with the measured one, ignores readings that do not fit (Mahalanobis distance) and bridges gaps of up to one second. |
| **Transfer learning** | All models | The data sets are small, so YOLO26 starts from COCO weights and Xception from ImageNet weights. |
| **Augmentation against shortcuts** | Xception | Many intact clips are painted blue. Some training crops are turned gray, so that colour alone does not give the answer away. |
| **Group-aware splitting** | All models | Photos of the same place or frames of the same video never appear in both training and test. For the close-ups, photos of the same place are found with SIFT keypoints and a RANSAC homography. |
| **Grouped five-fold cross-validation** | Xception | With only 211 clip seats, a single test split would be too small. Here every seat is tested once. |
| **Repeated training with three seeds** | Front camera, Xception | Shows how much of a score is luck. |
| **Recall-oriented threshold** | Xception | A missed defect costs more than a false alarm, so the threshold is chosen on validation data for at least 95% recall. |
| **Grad-CAM** | Xception | Shows which part of the photo led to the decision. |
| **Model-assisted labelling** (SAM 2.1) | Front camera | SAM drafts the track outlines, which are then reviewed and corrected. |

## Project status

- [x] Collect and clean data for all models
- [x] Rail following: label the tracks in the front-camera photos and train the model
- [x] Rail following: train YOLO26 with three seeds and score it on the test set
- [x] Fastener finding: build a data set from 4K drone videos, photos and UAV-RSOD frames and label tracks and clips
- [x] Fastener finding: train YOLO26 coarse-to-fine and score it on railways it never saw
- [ ] Fastener finding: correct the labels of real empty seats, train again and test on real missing clips
- [x] Clip confirmation: label the photos per clip seat, train Xception and test it with five-fold cross-validation
- [x] Join the three models in one workflow and run it on a simulated flight
- [ ] Clip confirmation: add photos of other railways and clip types
- [ ] Let the models control the flight
- [ ] Link the acoustic system to the drone
- [ ] Test in the field with a real drone

## Results

The charts are drawn by `plot_results.ipynb` from the scores saved in `results/`. Precision is the share of detections that are correct and recall the share of objects that are found. For the front camera they are mask scores: mAP50 combines both over all confidence levels and counts a mask as correct from 50% overlap; mAP50-95 averages this up to 95% overlap, so it also rewards exact outlines.

### Rail following (front camera)

251 photos, split so that photos by the same photographer and frames of the same video never cross between training, validation and test (151 / 50 / 50). The model is YOLO26s-seg, trained with three seeds. Validation shows the mean of the seeds, with one standard deviation as whisker. The seed 0 model (not the best seed) was then scored on the test set once.

<img src="results/front_camera_scores.png" alt="Rail-following scores. Validation: track mAP50 0.955, mAP50-95 0.718; train 0.994 and 0.688. Test: track precision 0.938, recall 0.781, mAP50 0.801, mAP50-95 0.501; train 0.872, 0.667, 0.727 and 0.486." width="100%">

The test score is lower than the validation score. The likely reason is that the test photos are harder: 18 of the 50 show three or more tracks (2 in validation), and more than half of them come from one photographer. With 50 photos the test score is also only a rough estimate.

**Steering over time.** The scores above are for single photos. In a video, the offset and angle of the followed track also pass through a Kalman filter, shown here on a drone video that the model never saw during training ([Pexels 14179365](https://www.pexels.com/video/14179365/)):

<img src="results/steering_filter.png" alt="Track angle over time, single readings and Kalman filter. Nearest track: the mean change per frame drops from 0.30 to 0.04 degrees. Second track: from 1.41 to 0.18 degrees, with 40 of 416 frames predicted." width="100%">

For the nearest track, the mean change of the angle from one frame to the next drops from 0.30 to 0.04 degrees; for the second track it drops from 1.41 to 0.18. The second track is no longer detected after 13 seconds: the filter carries on for one second and then reports it as lost. This shows a smoother signal, not a more accurate one, because the true angle in the video is unknown. The noise settings were measured on this same video and have to be measured again on the real drone.

### Fastener finding (ground camera)

One YOLO26s-seg model, trained on frames of drone videos and on photos ([data](#how-the-ground-camera-set-was-built)) and used coarse-to-fine, as described under [Methods](#methods). Every video belongs to one split only: one video for validation, two for the test, everything else for training. The test therefore shows railways the model has never seen. The scores are end to end: the strips are cut along the track the model found itself, not along the label. A clip counts as found from 50% overlap with its label. The confidence threshold (0.30) comes from the validation video. It was chosen before the empty seats described below were found in that video; with the corrected labels the best threshold would be 0.40, but the threshold was not changed after the test.

<img src="results/ground_camera_scores.png" alt="Clip precision, clip recall and track overlap. Validation video: 0.908, 0.952, 0.952. Test video 12991072: 0.968, 0.968, 0.957. Test video 13682353: 0.993, 0.932, 0.893." width="100%">

Together, 301 of the 317 test clips are found, with 6 false alarms. The track is found in all four test frames. One 4K frame takes about 0.09 seconds on an RTX 2080.

- **The test set was used twice.** An earlier version of this model was scored on the same frames once. The training set was enlarged after that. The test played no part in choosing this model or its threshold, and this model was scored once, but the test is no longer completely untouched.
- **Missed clips.** 10 of the 16 missed clips lie behind one mast shadow: the track outline ends there, so the rest of the track is never searched. Three more are on the last sleeper at the bottom edge of a frame. The other three are detected, but with a box too far off to count.
- **False alarms.** Five of the six lie on real clips, with a box that is too far off, covers only a part or is a second one for the same clip. The sixth is at the image edge.
- **Missing clips.** There is no test set with missing clips yet. On the test frames, 295 seats with an intact clip could be judged, and none was wrongly suspected to be missing. The search was also tried on a real drone video ([Pexels 4907960](https://www.pexels.com/video/4907960/), reversed) from which twelve clips were removed by editing, the outer and the inner one on six sleepers. The six outer seats are flagged, with one false alarm that lasts four frames. The six inner ones lie in deep shadow and are not judged. A flag needs at least 10 frames in which the seat was judged, nearly all of them empty. These rules were set on that same video, so this is not proof that they work elsewhere.
- **Real empty seats are not flagged.** A second check of all clip labels large enough to judge found 29 seats with the iron holder still in place but no clip, labelled as clips by mistake: 15 in the training images and 14 in the validation video (seven places, each seen in two frames). The labels are corrected in `labels/ground_labels.json`, where these seats are listed as `empty`, and the validation score above counts them as false alarms. The model calls all 14 empty seats in the validation video clips, with a confidence of 0.38 to 0.70, so none of them is flagged; the holder looks much like a clip from above. In the demo and in the edited video above, only bare concrete is left after the removal, which is easier. Training again with the corrected labels was not enough: 15 examples are too few. More real or synthetic empty seats are needed.
- **Small data.** Clips are labelled in three training videos, eight photos and the ten UAV-RSOD frames, and the test has four frames from two railways. The scores are a first estimate, not proof for any railway.
- **Shadow.** Clips in deep shadow are often not visible at all. In the first test video, the inner clips of one rail are too dark to label and are not scored. Four more test clips, under a cable or in shadow, cannot be recognised and are left out as well.
- **Distance.** The model is weaker from higher up, where the track is less than about 190 px wide. Missing clips are not judged there.
- **Spring clips and clamp plates only.** Other fastenings, such as spiked tie plates, are not detected.

### Clip confirmation (Xception)

The classifier judges one clip seat at a time: 211 seats in 155 photos are labelled, 89 with a missing clip and 122 with the clip in place ([`labels/clip_seats.csv`](labels/clip_seats.csv)). Photos of the same place are kept together, and five-fold cross-validation tests every seat once, with a model that never saw that place. The model design and the training settings are those of the ECARRNet notebook. The epoch and the decision threshold come from the validation fold.

<img src="results/xception_scores.png" alt="Clip confirmation test scores, mean of three seeds: precision 1.000, recall 0.989, F1 0.994, PR-AUC 0.999. Confusion matrix over all seeds: 264 of 267 missing clips found, none of 366 intact clips flagged by mistake." width="100%">

The whiskers go from the worst to the best of three seeds. mAP does not apply here, because the model classifies a photo and does not locate anything; PR-AUC is the matching measure. Each seed finds 88 of the 89 missing clips and flags none of the 122 intact ones.

- **The one miss.** All three seeds miss the same seat. It is empty, but an intact clip on the next sleeper is visible in the background of the crop.
- **These seats were tested before.** An earlier model with other training settings was scored on the same 211 seats, and so was this model with a first version of the split. After that run, a wider search found two photos of the same place, taken 18 seconds apart, in different folds. The time limit for grouping was therefore raised from 10 to 30 seconds and all 15 models were trained again. The scores above are from that last run. The reason for repeating it was the split, not the score (265 of 267 found, 2 of 366 false alarms), but the test is no longer untouched.
- **Two clip types.** The photos of 14 November show one type, most others a second one. Only 12 intact clips of the second type are in the data. None is flagged, but the three intact clips that come closest to being flagged all belong to this type.
- **No false alarms does not mean none will occur.** With 122 intact seats, a true rate of up to about 2.4% would still fit this result (rule of three).
- **Many false alarms on other railways.** All training photos come from one data set and were taken with a phone from close by. As a first check, the seed 0 models were run on labelled clips from other sources, at a threshold of 0.5. All six real empty seats in the UAV-RSOD frames are recognised, but 117 of 158 other seats there are flagged too, nearly all of them with the clip in place. These clips are only about 35 to 75 px wide. On two photos from Wikimedia Commons with larger clips (100 to 200 px), 22 of 40 intact clips are flagged, 20 of them of a bolted type that is not in the training data. The model therefore needs close-ups and training photos from more railways. The close-up in the demo is AI-generated, so it does not count as a test.

#### What changed since the 2024 version

This stage was developed in spring 2024 with the notebook [`Xception on fastener.ipynb`](https://github.com/SalmanEunus27/ECARRNET---RAILWAY-FAULT-DETECTION-JOURNAL) from the ECARRNet repository (Eunus et al., [*AI*, 2024](https://doi.org/10.3390/ai5020024)), on the Kaggle data set from 2020. The score was high but not reliable, because of **data leakage**: copies of the same photo were in both the training and the test data, so the model was partly tested on photos it already knew.

In 2026 the leakage was fixed. The model (Xception, Gaussian noise, a layer of 1024 neurons) and the training settings (Adamax, 50 epochs, batch size 8, 400 px) are still those of the notebook. What changed is how the data is split, labelled and tested:

| | 2024, published notebook | 2026, this repository |
|---|---|---|
| **Augmented copies** | Created first, then split at random, so copies of one photo land on both sides | Only original photos are split. Augmentation happens during training, on the training part only |
| **Photos of the same place** | Not considered | Kept in one group: photos taken within 30 seconds of each other, or matched by SIFT keypoints and a RANSAC homography |
| **Validation and test** | The same 20% for both | Separate: one fold picks the epoch and the threshold, another is only used for the test |
| **Amount of test data** | One random split | Five-fold cross-validation with three seeds, so every seat is tested |
| **Label** | One per photo, although a "defective" photo often shows an intact clip next to a missing one | One per clip seat, which is what the drone has to decide |
| **Input** | Pixels divided by 255 | Normalised the way the ImageNet weights expect |
| **Code** | Keras | Ported to PyTorch |

The scores of the two versions are not compared here, because they answer different questions on different test data. Ten of the 155 photos have no capture time in their file name. For those, grouping relies on image matching alone, so a pair of photos of the same place could still have been missed.

## Data

| Model | Source | Content | License |
|---|---|---|---|
| Clip confirmation | [Railway Track Fault Detection](https://www.kaggle.com/datasets/salmaneunus/railway-track-fault-detection) (Eunus et al., Kaggle) | 155 phone photos from 2020, labelled per clip seat | © original authors; photos are not included here |
| Fastener finding | 4K drone videos from [Pexels](https://www.pexels.com) ([list](#how-the-ground-camera-set-was-built)) | 104 top-down frames from 25 videos, 3,099 clips | Pexels License |
| Fastener finding | Photos from Pexels, Pixabay and Wikimedia Commons ([list](#how-the-ground-camera-set-was-built)) | 11 photos, 945 clips | Pexels License, Pixabay Content License, CC BY-SA |
| Fastener finding | [UAV-RSOD](https://doi.org/10.5281/zenodo.12606374) (Rampriya et al., [Scientific Data, 2024](https://doi.org/10.1038/s41597-024-03952-3)) | 10 of its 315 frames, 157 clips, labelled again for this project | CC BY 4.0 |
| Rail following | Photos from Wikimedia Commons and Openverse (mostly Flickr), plus a few frames of free drone videos | 251 photos along the track, 465 track and 47 train outlines | Free licenses, different per photo |

The rail-following photos are included in [`data/front`](data/front) with their outlines; the author, license and link of every photo are in [`data/front/sources`](data/front/sources). Five frames of a Pexels video are left out, but their labels are there. The other images are not redistributed: the Kaggle photos have no open license, and Pexels and Pixabay frames may not be shared as a collection. Their labels are in [`labels/`](labels).

### How the rail-following set was built

I found no ready-made data set of forward-looking views along a track, so this one was collected from the internet:

- **Sources:** 165 photos from Wikimedia Commons, 68 from Flickr (found through Openverse) and 18 frames from free drone videos. Only freely licensed images were used, and the author, license and link of every photo were recorded.
- **Segmentation:** every visible track and train is outlined with a polygon. The first photos were outlined by hand in Roboflow. For the later ones, SAM 2.1 (Segment Anything, large model) was used to draft masks. The outlines were then reviewed and corrected, and photos without a clean outline were dropped.
- **Known bias:** straight, simple scenes are over-represented. Many photos with switches, sharp curves or more than four tracks were left out, which probably contributes to the missed tracks in the test set.

### How the ground-camera set was built

I found no public data set of top-down 4K drone frames with labelled rail clips, so this one was put together from three sources, 125 images with 4,201 clips in total:

- **Drone videos (104 frames).** One frame every five seconds from free 4K videos that look straight down, or nearly so. Frames that show little new were left out. Clips are labelled in six videos where they are large enough to recognise; the others only teach the model what a track looks like.
- **Photos (11).** Free photos of other railways, one per place. Several are close-ups, because the drone frames show clips mostly from higher up. These are used at several scales.
- **UAV-RSOD (10 frames).** Drone frames from a lower height, where clips look larger. 309 of the 315 frames in that data set show the same 10 to 12 m of track. Ten frames already cover this stretch; more would only repeat the same clips and outweigh the other railways.

How they were labelled:

- **Labels:** semi-automatic. The rail lines were read off enlarged crops. A script then found the sleepers, placed a box at every clip seat and aligned it to the average clip image. No model predictions were used for the validation and test labels, so they are independent of the detector.
- **Rules:** clips that are covered or too dark to see are not labelled, and neither are spiked tie plates. Bolted clamp plates count as fasteners.
- **Check:** all 118 training images were checked twice on enlarged previews before training. This removed about 190 of 3,900 clip labels, mostly boxes on clips that cannot be seen. A later check of all clips of about 20 px and more, including validation and test, found 29 empty seats labelled as clips, which are now listed separately.

Videos for training: [2530263](https://www.pexels.com/video/2530263/), [4066339](https://www.pexels.com/video/4066339/), [4336523](https://www.pexels.com/video/4336523/), [5558756](https://www.pexels.com/video/5558756/), [7683200](https://www.pexels.com/video/7683200/), [10398642](https://www.pexels.com/video/10398642/), [12279205](https://www.pexels.com/video/12279205/), [12503598](https://www.pexels.com/video/12503598/), [12622437](https://www.pexels.com/video/12622437/), [12784431](https://www.pexels.com/video/12784431/), [12784810](https://www.pexels.com/video/12784810/), [12982966](https://www.pexels.com/video/12982966/), [12982977](https://www.pexels.com/video/12982977/), [13610877](https://www.pexels.com/video/13610877/), [14007428](https://www.pexels.com/video/14007428/), [14038348](https://www.pexels.com/video/14038348/), [14212221](https://www.pexels.com/video/14212221/), [15497638](https://www.pexels.com/video/15497638/), [15602504](https://www.pexels.com/video/15602504/), [15980927](https://www.pexels.com/video/15980927/), [16808977](https://www.pexels.com/video/16808977/), [17218255](https://www.pexels.com/video/17218255/). Validation: [13914669](https://www.pexels.com/video/13914669/). Test: [12991072](https://www.pexels.com/video/12991072/), [13682353](https://www.pexels.com/video/13682353/).

Photos: Pexels [17402494](https://www.pexels.com/photo/17402494/) (franki frank), [38730217](https://www.pexels.com/photo/38730217/) (giantasparagus), [7094428](https://www.pexels.com/photo/7094428/) (muhammed emin topaloglu), [5777587](https://www.pexels.com/photo/5777587/) (swd001), [3947562](https://www.pexels.com/photo/3947562/) (tomfisk), [22302791](https://www.pexels.com/photo/22302791/) (vasilis karkalas); Pixabay [2009906](https://pixabay.com/photos/2009906/) (pat_loonytoon), [140842](https://pixabay.com/photos/140842/) (mard), [3917559](https://pixabay.com/photos/3917559/) (u_toi0ksn6); Wikimedia Commons [Gleisrost mit Bockschwelle](https://commons.wikimedia.org/wiki/File:C01_258_Gleisrost_mit_Bockschwelle.jpg) (Falk2, CC BY-SA 4.0), [Oberbau W](https://commons.wikimedia.org/wiki/File:S1824_Oberbau_W_(umspurbar),_Regelspurstellung.jpg) (Falk2, CC BY-SA 3.0).

## Troubleshooting

- **Ultralytics saves to `runs/detect/models/...` and `best.pt` is not found.** Ultralytics 8.4 nests a relative `project` path under `runs/detect/`. Pass an absolute path: `project=Path("models").resolve()`.
- **Training diverges: the class loss explodes and validation turns to NaN.** With a batch of 4, the Ultralytics defaults start the bias learning rate at 0.1 and update the weights only once every 16 batches. Set `optimizer="AdamW"`, `lr0=0.0005`, `warmup_bias_lr=0.0` and `nbs` equal to the batch size.
- **The track centre line zigzags.** A mask can consist of several pieces, and Ultralytics joins them into one polygon. Keep only the largest piece before computing the centre (`largest_piece` in `train_rail.ipynb`).
- **Close to the ground, clips of the right rail are never found.** The strips were cut off at 1280 px, so once the track was wider than about 670 px, the second rail was outside the strip. Keep the whole track width and let Ultralytics shrink the strip; the clips are large enough there.
- **Close to the ground, a vertical track is treated as a horizontal one.** When only a short piece is in view, the track is wider than long, and comparing the two lengths gives the wrong direction. First check which way the outline reaches from one image edge to the other (`is_horizontal` in `train_fastener.ipynb`).
- **Training run as a script on Windows fails when the data loader starts.** Worker processes import the script again. Put the code under `if __name__ == "__main__":`.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# install torch + torchvision for your GPU: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

Training notebooks: `train_rail.ipynb` (rail following), `train_fastener.ipynb` (fastener finding), and `prepare_data.ipynb` followed by `train_xception.ipynb` (clip confirmation). `run_system.ipynb` runs the three trained models as one workflow and makes the demo video; its input videos are not included. `plot_results.ipynb` draws the result charts.

The trained weights are in [`models/`](models): the front camera model with its two extra seeds, the ground camera model and one of the 15 Xception models (fold 0, seed 0). The other 14 Xception models are 1.3 GB together and are not included.

## License

Code: MIT. Ultralytics YOLO is licensed under AGPL-3.0, and so are the YOLO weights trained with it in `models/`. Dataset licenses are listed above; the photos in `data/front` keep their own licenses. The example pictures in `results/` keep the licenses of their photos, given in the captions.
