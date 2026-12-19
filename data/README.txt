data/  (only front/ and this file are on GitHub; the rest stays local because of licences and size)

front/        front camera: 251 forward-looking photos
  images/     the photos
  labels/     polygons, same file names (0 = railway, 1 = train)
  sources/    author and licence of every photo
ground/       ground camera: the 125 labelled images named in labels/ground_labels.json (hard links into sources/)
clips/        Xception: 348 Kaggle phone photos (clip seats are listed in labels/clip_seats.csv)
demo/         the drone video of the steering chart and the real video with 12 clips removed; never used for training
sources/      original collections behind ground/
  kareler_5sn/  top-down 4K frames from drone videos, chosen by hand; ekfotolar/ holds 11 extra photos with sources.csv
  uav_rsod/     public drone dataset; 10 of its frames are used

built/        train/val/test splits made by the notebooks, can be rebuilt
  front/      train_rail.ipynb
  ground/     train_fastener.ipynb
  clips/      prepare_data.ipynb (5 folds)

work/         scripts behind the README pictures
  system_demo/       joined demo: demo.py (with the helper try_.py), its two input videos and demo.mp4
  system_animation/  Blender scene of the system animation (scene.py renders, assemble.py builds the webp)
  examples/          make.py builds the example grids in the README
  ground_test/       final_test.pkl: ground camera detections on the test frames (the test is used up, keep this)

models/  (the .pt files are on GitHub, except 14 of the 15 Xception models; training curves stay local)
  front_camera/   front_camera_yolo26.pt (seed 0), _s1, _s2, each with its training curves
  ground_camera/  ground_camera_yolo26.pt with its training curves
  xception/       xception_fold{0-4}_s{0-2}.pt
