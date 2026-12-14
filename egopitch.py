"""EgoPitch.
does a first-person video show the right players in the right places, on the right teams?
The truth is SoccerNet's game state (Labels-GameState.json), not our tracker. Every true person is projected into the
viewer's camera as a 1.8 m tall box, and boxes mostly hidden behind nearer ones are dropped. YOLO finds people in the video;
detections whose feet are not on the pitch (crowd, stands) are ignored. Expected and detected people are paired by foot
position (Hungarian, gated at half a box height). Scores: players kept (recall), players invented per frame, precision,
team accuracy (shirt colour vs. the two team colours seen in the broadcast) and bearing error. Run after pov.py:
python scripts/egopitch.py   (reads outputs/021, writes outputs/021/egopitch.json)"""
import glob, json, math
import cv2, imageio, numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment

# pov.py first person camera
OUT  = "outputs/021"
PW =  1280
PH = 720
FPX = 640
TILT = math.radians(8)  

# viewer's camera at frame t
def view(t):  
    z = np.array([*(fwd[t] * math.cos(TILT)), math.sin(TILT)])
    y = np.array([0, 0, 1.]) - z[2] * z
    y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z]), np.array([*eye[t], -1.7])

# who we should expect to see (labelled) and mostly not hidden behind someone else
def expected(t):
    rotation, eye_pos = view(t)
    ppl = [p for p in people[t]]
    if ppl:  # the viewer is the true person nearest the eye
        d = [math.hypot(p["x"] - eye_pos[0], p["y"] - eye_pos[1]) for p in ppl]
        if min(d) < 2:
            ppl.pop(int(np.argmin(d)))
    boxes = []
    for p in ppl:
        foot, head = rotation @ (np.array([p["x"], p["y"], 0]) - eye_pos), rotation @ (np.array([p["x"], p["y"], -1.8]) - eye_pos)
        if foot[2] < .5 or head[2] < .5:
            continue
        cx, cy = PW / 2, PH / 2                 
        u = cx + FPX * foot[0] / foot[2]           
        v_foot = cy + FPX * foot[1] / foot[2]    
        v_head = cy + FPX * head[1] / head[2]
        if 0 <= u < PW and v_head < PH and v_foot > 0:
            boxes.append(dict(p, u=u, vf=v_foot, vh=v_head, depth=foot[2]))
    buf, vis = np.zeros((PH // 4, PW // 4), bool), []  # paint near to far at quarter resolution: who owns each pixel
    for b in sorted(boxes, key=lambda b: b["depth"]):
        # estimated width to height ratio
        w = (b["vf"] - b["vh"]) / 3
        x0 = max(int((b["u"] - w / 2) / 4), 0)
        x1 = min(int((b["u"] + w / 2) / 4) + 1, PW // 4)
        y0 = max(int(b["vh"] / 4), 0)
        y1 = min(int(b["vf"] / 4) + 1, PH // 4)
        free = ~buf[y0:y1, x0:x1]
        if free.size and free.mean() > .5:
            vis.append(b)
        buf[y0:y1, x0:x1] = True
    return vis

 # does the ray through pixel (u, v) of the viewer's camera hit the pitch?
def on_pitch(t, u, v): 
    rotation, eye_pos = view(t)
    d = rotation.T @ np.array([(u - PW / 2) / FPX, (v - PH / 2) / FPX, 1])
    if d[2] <= 0:  # ray must go down to reach the ground
        return False
    P = eye_pos + (-eye_pos[2] / d[2]) * d
    # 2m margin
    return abs(P[0]) < 54.5 and abs(P[1]) < 36

# median Lab colour of the torso: 20-50% down the box, middle 40% across
def shirt(img, l, t, w, h):
    top = max(int(t + .2 * h), 0)
    bottom = max(int(t + .5 * h), 0)   
    left = max(int(l + .3 * w), 0)   
    right = max(int(l + .7 * w), 0)   
    crop = img[top:bottom, left:right]
    if crop.size:
        return np.median(cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).reshape(-1, 3), 0)  
    else:
        return None

# Hungarian algorithm on foot distance 
def match(exp, det):  
    if not exp or not det:
        return []
    # how far detection j's feet are from expected person i's feet
    cost = np.zeros((len(exp), len(det)))
    for i, e in enumerate(exp):
        expected_foot_v = min(e["vf"], PH)         
        box_height = max(e["vf"] - e["vh"], 1)    
        for j, d in enumerate(det):
            foot_distance = math.hypot(d["u"] - e["u"], d["vf"] - expected_foot_v) 
            cost[i, j] = foot_distance / box_height
    return [(i, j) for i, j in zip(*linear_sum_assignment(cost)) if cost[i, j] < .5]

def score(frames):
    n_exp = n_det = n_hit = n_team = n_team_ok = 0
    bearing = []
    for t, img in enumerate(frames):
        img = cv2.resize(img, (PW, PH), interpolation=cv2.INTER_AREA)
        exp = expected(t)
        det = []
        for left, top, right, bottom in yolo.predict(np.ascontiguousarray(img[..., ::-1]), classes=[0], conf=.25, verbose=False)[0].boxes.xyxy.cpu().numpy():
            if on_pitch(t, (left + right) / 2, min(bottom, PH - 1)):
                det.append(dict(u=(left + right) / 2, vf=bottom, shirt=shirt(img, left, top, right - left, bottom - top)))
        pairs = match(exp, det)
        n_exp, n_det, n_hit = n_exp + len(exp), n_det + len(det), n_hit + len(pairs)
        for i, j in pairs:
            bearing.append(abs(math.degrees(math.atan((det[j]["u"] - PW / 2) / FPX) - math.atan((exp[i]["u"] - PW / 2) / FPX))))
            if exp[i]["role"] == "player" and exp[i]["team"] in team_col and det[j]["shirt"] is not None:
                n_team += 1
                n_team_ok += min(team_col, key=lambda k: np.linalg.norm(team_col[k] - det[j]["shirt"])) == exp[i]["team"]
    return {"players_kept": n_hit / max(n_exp, 1), "players_invented_per_frame": (n_det - n_hit) / len(frames),
            "precision": n_hit / max(n_det, 1), "team_accuracy": n_team_ok / n_team if n_team else None,
            "bearing_error_deg": float(np.mean(bearing)) if bearing else None, "expected_per_frame": n_exp / len(frames)}

if __name__ == "__main__":
    from ultralytics import YOLO

    cams = json.load(open("outputs/stage1/021/cameras.json"))
    T, viewer = len(cams), json.load(open(f"{OUT}/metrics.json"))["track"]

    # viewer's eye and gaze, same as pov.py does
    ok = [i for i, c in enumerate(cams) if c["camera"]]
    cam = [cams[min(ok, key=lambda j: abs(j - i))]["camera"] for i in range(T)]
    R = np.array([c["rotation_matrix"] for c in cam])
    C = np.array([c["position_meters"] for c in cam])
    A = gaussian_filter1d((C - (C[:, 2] / R[:, 2, 2])[:, None] * R[:, 2])[:, :2], 3, axis=0, mode="nearest")

    df = pd.read_csv("outputs/stage1/021/players.csv").dropna(subset=["x_m"])
    df["t"] = df.frame.map({c["frame"]: i for i, c in enumerate(cams)})
    g = df[df.track_id == viewer]
    ts = np.arange(g.t.min(), g.t.max() + 1)
    xy = gaussian_filter1d(np.stack([np.interp(ts, g.t, g.x_m), np.interp(ts, g.t, g.y_m)], 1), 2, axis=0, mode="nearest")
    eye = xy[np.clip(np.arange(T) - ts[0], 0, len(ts) - 1)]
    fwd = gaussian_filter1d(A - eye, 4, axis=0, mode="nearest")
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)

    # ground truth
    clip_dir = glob.glob("data/SoccerNetGS/*/SNGS-021")[0]
    lab = json.load(open(f"{clip_dir}/Labels-GameState.json"))
    frame_of = {im["image_id"]: i for i, im in enumerate(sorted(lab["images"], key=lambda im: im["file_name"]))}
    people = [[] for _ in range(T)]
    for a in lab["annotations"]:
        t = frame_of.get(a["image_id"], T)
        if a.get("supercategory") == "object" and a.get("bbox_pitch") and t < T:
            bi, at = a["bbox_image"], a["attributes"]
            people[t].append(dict(x=a["bbox_pitch"]["x_bottom_middle"], y=a["bbox_pitch"]["y_bottom_middle"], team=at.get("team"), role=at.get("role"), box=(bi["x_center"] - bi["w"] / 2, bi["y_center"] - bi["h"] / 2, bi["w"], bi["h"])))

    # median shirt colour of team's outfield players in broadcast frames
    shirts = {"left": [], "right": []}
    clip = sorted(glob.glob(f"{clip_dir}/img1/*.jpg"))
    for t in range(0, T, 5):
        img = cv2.imread(clip[t])[..., ::-1]
        for p in people[t]:
            if p["role"] == "player" and p["team"] in shirts and (s := shirt(img, *p["box"])) is not None:
                shirts[p["team"]].append(s)
    team_col = {k: np.median(v, 0) for k, v in shirts.items() if v}
    yolo = YOLO("yolo11x.pt")
    read = lambda name: [f for f in imageio.get_reader(f"{OUT}/{name}.mp4")]
    videos = {"render": [f[540:, :960] for f in read("pov")], "guided": read("guided"), "baseline": read("baseline")}
    n = min(len(v) for v in videos.values())  # same frames for every method
    result = {k: score(v[:n]) for k, v in videos.items()}
    result.update(frames=n, viewer_track=viewer)
    json.dump(result, open(f"{OUT}/egopitch.json", "w"), indent=1)
    print(json.dumps(result, indent=1))
