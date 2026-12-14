"""Newest TrackLab state -> outputs/stage1/<name>/cameras.json (PnLCalib camera per frame, null if it failed)
and players.csv (each tracked box with its bottom-middle on the pitch, metres). Usage: export_stage1.py <name>"""
import glob
import json
import os
import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

state_files = glob.glob("outputs/**/*.pklz", recursive=True)
newest_state = max(state_files, key=os.path.getmtime)
archive = zipfile.ZipFile(newest_state)
image_table_name = next(member for member in archive.namelist() if member.endswith("_image.pkl"))
detection_table_name = image_table_name.replace("_image", "")
images = pd.read_pickle(archive.open(image_table_name)).sort_values("frame")
detections = pd.read_pickle(archive.open(detection_table_name))
out_dir = Path("outputs/stage1") / sys.argv[1]
out_dir.mkdir(parents=True, exist_ok=True)

cams = []
for row in images.itertuples():
    cam = None
    if row.parameters:
        cam = {}
        for key, value in row.parameters.items():
            cam[key] = np.asarray(value).tolist()
    cams.append({"frame": int(row.frame), "image_id": str(row.Index), "camera": cam})

with open(out_dir / "cameras.json", "w") as f:
    json.dump(cams, f)

tracked = detections[detections.track_id.notna()].join(images["frame"], on="image_id")
pitch_x, pitch_y = [], []
for point in tracked.bbox_pitch:
    if isinstance(point, dict):
        pitch_x.append(point["x_bottom_middle"])
        pitch_y.append(point["y_bottom_middle"])
    else:
        pitch_x.append(np.nan)
        pitch_y.append(np.nan)

boxes = np.stack(tracked.bbox_ltwh.values)
players = pd.DataFrame({
    "frame": tracked.frame,
    "track_id": tracked.track_id.astype(int),
    "x_m": pitch_x,
    "y_m": pitch_y,
    "box_l": boxes[:, 0],
    "box_t": boxes[:, 1],
    "box_w": boxes[:, 2],
    "box_h": boxes[:, 3],
})
players = players.sort_values(["frame", "track_id"])
players.to_csv(out_dir / "players.csv", index=False)
n_calibrated = sum(cam["camera"] is not None for cam in cams)
print(f"{out_dir}: {n_calibrated}/{len(cams)} frames calibrated, "
      f"{len(tracked)} tracked detections, {tracked.track_id.nunique()} tracks")