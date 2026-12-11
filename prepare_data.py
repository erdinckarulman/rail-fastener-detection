"""Build the Xception training set from the Roboflow export in data/raw/roboflow.

data/xception/  one crop per fastener, defective / non_defective, split into train / val / test

In the drone system Xception sees a top-down close-up of one fastener, so every labelled fastener box in the
Roboflow photos becomes one crop. Photos are split before cropping, so near-identical photos and all crops of
one photo always end up in the same split.

Usage: python prepare_data.py
"""
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

root = Path(__file__).parent / "data"
raw = root / "raw" / "roboflow"
out = root / "xception"
if out.exists():
    raise SystemExit(f"{out} already exists, delete it first so old files don't mix in")

CLASSES = ["fastener", "fastener-2", "fastener2_broken", "fastener_broken", "missing", "trackbed_stuff"]
CROP_CLASS = {0: "non_defective", 1: "non_defective", 2: "defective", 3: "defective", 4: "defective"}  # 5 is not a fastener
MARGIN = 1.5  # crop side = 1.5x the longer box side, so the clip is seen with its sleeper and rail around it
# Photos that must not be used: the Kaggle 2020 phone photos (IMG_2020...) and the "B--12-"-style family, which holds
# renamed copies of the same 2020 photos plus internet images (one with a stock-photo watermark).
EXCLUDED = re.compile(r"^(IMG_2020|[A-Za-z]+--\d+-)")


def split_groups(labels, groups):
    """7 folds of ~14%: one is test, one is val, the rest is train; class ratio kept similar, groups never split."""
    folds = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=0).split(labels, labels, groups)
    split = ["train"] * len(labels)
    for name, (_, idx) in zip(("test", "val"), folds):
        for i in idx:
            split[i] = name
    assert len(set(zip(groups, split))) == len(set(groups)), "a group was split across sets"
    return split


def thumbnails(img):
    """16x16 grayscale thumbnail in all 8 rotations / flips, normalised, for near-duplicate search."""
    small = img.convert("L").resize((16, 16), Image.Resampling.BILINEAR)
    out = []
    for k in range(4):
        for t in (small.rotate(90 * k), small.rotate(90 * k).transpose(Image.Transpose.FLIP_LEFT_RIGHT)):
            a = np.asarray(t, dtype=float).ravel()
            out.append((a - a.mean()) / (a.std() + 1e-6) / 16)  # dot product of two thumbnails = correlation
    return np.stack(out)


# The uploader baked augmented copies into the export, several per photo: cutout squares, rotations by any angle
# (black corners), brightness and colour shifts, 90-degree turns and flips. Our own augmentation runs during training,
# so keep only the copy closest to the untouched original:
# 1. no black areas: cutout squares and free-angle rotations both leave pure-black pixels
# 2. among those, colours closest to the photos of the same camera family that have a single copy: those were never
#    augmented (they come from the original valid split), so they show the real colours of that camera.
#    Colours are compared as a histogram of chromaticity (R and G share of each pixel), which catches hue shifts
#    that a mean colour misses. Photos whose every copy is far off (e.g. green rails, purple ballast) are dropped.
# 90-degree turns and flips cannot be undone, but a top-down view has no "right way up", so they stay realistic.
MAX_COLOUR_DISTANCE = 0.7  # untouched photos reach up to ~0.9 from their family, clearly shifted copies start at ~0.78


def colour_features(img):
    a = np.asarray(img.convert("RGB").resize((128, 128)), dtype=float)
    total = a.sum(axis=2) + 1e-6
    hist, _, _ = np.histogram2d((a[..., 0] / total).ravel(), (a[..., 1] / total).ravel(), bins=10,
                                range=[[0.15, 0.55], [0.15, 0.55]])
    return (a.max(axis=2) < 3).mean(), hist.ravel() / hist.sum()


copies, excluded = defaultdict(list), set()  # original name -> [(black pixel share, chromaticity histogram, image path)]
for img_path in sorted(raw.glob("*/images/*")):
    orig = re.sub(r"_(jpg|jpeg|png)\.rf\.\w+\.\w+$", "", img_path.name, flags=re.I)
    if EXCLUDED.match(orig):
        excluded.add(orig)
        continue
    with Image.open(img_path) as img:
        copies[orig].append((*colour_features(img), img_path))
family = lambda orig: re.sub(r"\d+", "N", orig)  # e.g. GOPRN_JPG, N_N_N_N
untouched = defaultdict(list)
for orig, cs in copies.items():
    if len(cs) == 1:
        untouched[family(orig)].append(cs[0][1])
photos, no_clean, off_colour = [], 0, 0
for orig, cs in sorted(copies.items()):
    ref = np.mean(untouched.get(family(orig)) or [h for _, h, _ in cs], axis=0)  # no untouched photo: mean of copies
    clean = [(np.abs(h - ref).sum(), path) for black, h, path in cs if black <= 0.01]
    if not clean:
        no_clean += 1
    elif min(clean)[0] > MAX_COLOUR_DISTANCE:
        off_colour += 1
    else:
        photos.append((orig, min(clean)[1]))
print(f"{len(excluded)} photos excluded (Kaggle 2020 / internet), {len(copies)} kept as originals, dropped {no_clean} "
      f"(black areas in every copy) and {off_colour} (colours shifted in every copy) -> {len(photos)} photos")


def name_group(orig):
    """Photos that were taken in one go share a key: same video, same 20 s burst, or GoPro shots close in number."""
    if m := re.fullmatch(r"\d+_(20\d{12})", orig):  # phone photo, YYYYMMDDHHMMSS
        return "time", datetime.strptime(m[1], "%Y%m%d%H%M%S")
    if m := re.fullmatch(r"(1\d{9})_\d+_png", orig):  # frames of one video, prefix is a unix timestamp
        return "video:" + m[1]
    if m := re.fullmatch(r"GOPR(\d+)_\w+", orig):
        return f"gopro:{int(m[1]) // 10}"  # shortcut: no timestamps in the names, so blocks of 10 consecutive shots
    return "photo:" + orig


# union-find over name groups and near-duplicates, so every chain of similar photos lands in one split
parent = list(range(len(photos)))


def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


keys, last_time, burst = {}, None, 0
timed = sorted((name_group(o)[1], i) for i, (o, _) in enumerate(photos) if isinstance(name_group(o), tuple))
for t, i in timed:
    if last_time and (t - last_time).total_seconds() > 20:
        burst += 1
    keys.setdefault(f"burst:{burst}", i)
    parent[find(i)] = find(keys[f"burst:{burst}"])
    last_time = t
for i, (orig, _) in enumerate(photos):
    g = name_group(orig)
    if not isinstance(g, tuple):
        parent[find(i)] = find(keys.setdefault(g, i))

thumbs = []
for _, path in photos:
    with Image.open(path) as img:
        thumbs.append(thumbnails(img))
upright = np.stack([t[0] for t in thumbs])
for i, t in enumerate(thumbs):
    sim = (t @ upright[i + 1:].T).max(axis=0)  # best match over the 8 orientations of photo i
    for j in np.flatnonzero(sim >= 0.95) + i + 1:
        parent[find(int(j))] = find(i)
groups = [find(i) for i in range(len(photos))]


def read_boxes(img_path):
    lines = (img_path.parent.parent / "labels" / (img_path.stem + ".txt")).read_text().splitlines()
    return [(int(line.split()[0]), *map(float, line.split()[1:5])) for line in lines if line.strip()]


has_defect = [int(any(CROP_CLASS.get(c) == "defective" for c, *_ in read_boxes(p))) for _, p in photos]
split = split_groups(has_defect, groups)

counts = Counter()
for (orig, path), s in zip(photos, split):
    with Image.open(path) as img:
        img = img.convert("RGB")
        W, H = img.size
        for k, (c, x, y, w, h) in enumerate(read_boxes(path)):
            if c not in CROP_CLASS:
                continue
            side = MARGIN * max(w * W, h * H)
            left = min(max(x * W - side / 2, 0), W - side) if side < W else 0
            top = min(max(y * H - side / 2, 0), H - side) if side < H else 0
            crop = img.crop((round(left), round(top), round(left + min(side, W)), round(top + min(side, H))))
            (out / s / CROP_CLASS[c]).mkdir(parents=True, exist_ok=True)
            crop.save(out / s / CROP_CLASS[c] / f"{orig}_{k}.jpg", quality=95)
            counts[s, CROP_CLASS[c]] += 1
for s in ("train", "val", "test"):
    print(f"xception {s:5s} {split.count(s):3d} photos  defective {counts[s, 'defective']:4d}  "
          f"non_defective {counts[s, 'non_defective']:4d}")

assert all(not Image.open(p).getexif() for p in out.rglob("*.jpg")), "EXIF (GPS) left in output"
print("done, no EXIF in output")
