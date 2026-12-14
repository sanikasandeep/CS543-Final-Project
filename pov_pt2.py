def render(V1, K1, w, h, extra=None, unseen=False, broadcast=False):
    if unseen == True:
        c0 = (~real).float()[:, None].expand(-1, 3)  
    else:
        c0 = torch.sigmoid(c_l)
    if unseen and extra is not None:
        extra = [extra[0], torch.zeros_like(extra[1]), *extra[2:]]
    bg = []
    for x in (means, c0, torch.sigmoid(o_l), s_l.exp()):
        if broadcast:
            bg.append(x[~hide])
        else:
            bg.append(x)
    # get pos, colors, opacities, and scales from static scene
    bg_pos, bg_col, bg_opa, bg_scl = bg
    goal_pos = goal                   
    goal_col = gcol * (not unseen)   
    goal_opa = gop                
    goal_scl = gsc 
    positions = [bg_pos, goal_pos]
    colors = [bg_col, goal_col]
    opacities = [bg_opa, goal_opa]
    scales = [bg_scl, goal_scl]
    # get player pos, colors, opacities, and scales 
    if extra is not None:                   
        pl_pos, pl_col, pl_opa, pl_scl = extra
        positions.append(pl_pos)
        colors.append(pl_col)
        opacities.append(pl_opa)
        scales.append(pl_scl)
    positions = torch.cat(positions)            
    colors = torch.cat(colors)               
    opacities = torch.cat(opacities)            
    scales = torch.cat(scales)  

    rotations = torch.zeros(len(positions), 4, device=dev)
    rotations[:, 0] = 1    
    img, _, _ = rasterization(
        positions, rotations, scales, opacities, colors, V1[None], K1[None], w, h,
        render_mode="RGB+ED" if unseen else "RGB",
        backgrounds=(torch.ones(3, device=dev) if unseen else torch.sigmoid(sky_l))[None],
        packed=False,
        rasterize_mode="antialiased",
        near_plane=0.05,
    )
    if unseen == True:
        return img[0]
    else:
        return img[0].clamp(0, 1)

for it in range(3001):
    t = np.random.randint(bT)
    keep = ~bexcl[t]
    # compute L1 loss on pixel colors
    rendered = render(bV[t], bKh[t], w2, h2, broadcast=True) 
    target = btgt[t].float() / 255                           
    err = (rendered - target).abs().mean(-1)             
    loss = (err * keep).sum() / keep.sum()                
    opt.zero_grad()
    loss.backward()
    opt.step()
    if it % 500 == 0:
        print(f"fit {it}/3000: L1 {loss.item():.4f}", flush=True)

# painting line marks, jittery calibration smears thin lines into the grass
with torch.no_grad():  
    c_l[on_line] = torch.logit(torch.tensor(.9, device=dev))

# first-person camera
aim = []
for t in range(T):
    cam_pos  = C[t]          
    view_dir = R[t, 2]       # direction the camera looks, in world coords
    # walk along the view ray until z = 0 
    s = -cam_pos[2] / view_dir[2]
    aim.append(cam_pos + s * view_dir)
aim = torch.stack(aim).cpu().numpy()[:, :2]                  
A = gaussian_filter1d(aim, sigma=3, axis=0, mode="nearest") # smoothing
candidates = []
for track_id, (track_frames, _, seen_frames) in tracks.items():
    spans_most_of_clip = len(track_frames) >= 0.8 * T    
    has_appearance = len(seen_frames) > 0               
    if spans_most_of_clip and has_appearance:
        candidates.append(track_id)
if not candidates:
    candidates = list(tracks)
track = min(candidates, key=lambda k: np.linalg.norm(tracks[k][1] - A[tracks[k][0]], axis=1).mean())                      
long = candidates
ts, xy, _ = tracks[track]
eye = xy[np.clip(np.arange(T) - ts[0], 0, len(ts) - 1)]
fwd = gaussian_filter1d(A - eye, 4, axis=0, mode="nearest")
fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
pw = 1280
ph = 720
tilt = math.radians(8)
fpx = 640  
Kp = torch.tensor([[fpx, 0, pw / 2], [0, fpx, ph / 2], [0, 0, 1]], device=dev)

# building first person camera for frame t
def pov_view(t):
    eye_pos = np.array([eye[t][0], eye[t][1], -1.7])
    horizontal = fwd[t] * math.cos(tilt)    
    vertical = math.sin(tilt)       
    forward = np.array([horizontal[0], horizontal[1], vertical])
    world_down = np.array([0., 0., 1.])
    down = world_down - np.dot(world_down, forward) * forward
    down /= np.linalg.norm(down)
    right = np.cross(down, forward)
    rotation = np.stack([right, down, forward])
    view = np.eye(4)
    view[:3, :3] = rotation
    view[:3, 3] = -rotation @ eye_pos
    return torch.tensor(view, dtype=torch.float32, device=dev), eye_pos

# load SDXL inpainting in half precision 
pipe = AutoPipelineForInpainting.from_pretrained("diffusers/stable-diffusion-xl-1.0-inpainting-0.1", torch_dtype=torch.float16, variant="fp16").to(dev)
pipe.set_progress_bar_config(disable=True)
keyframes = []
with torch.no_grad():
    for t in range(0, T, 10):
        view, _ = pov_view(t)
        image = render(view, Kp, pw, ph)                                 
        unseen_mask = render(view, Kp, pw, ph, unseen=True)[..., 0] > .5  
        if unseen_mask.float().mean() < .01:
            continue    
        image_pil = Image.fromarray((image.cpu().numpy() * 255).astype(np.uint8)).resize((1024, 576))
        mask_np = unseen_mask.cpu().numpy().astype(np.uint8) * 255
        mask_np = cv2.dilate(mask_np, np.ones((9, 9), np.uint8))           
        mask_pil = Image.fromarray(mask_np).resize((1024, 576))
        filled = pipe(
            "packed football stadium stands full of spectators, green grass pitch, floodlights, night sky, realistic broadcast photo",
            negative_prompt="cartoon, painting, blurry, text, watermark, people close up",
            image=image_pil,
            mask_image=mask_pil,
            width=1024,
            height=576,
            strength=0.99,                           
            num_inference_steps=25,
            generator=torch.Generator(dev).manual_seed(t)).images[0]
        filled_half = torch.from_numpy(np.array(filled.resize((pw // 2, ph // 2)))).to(dev).float() / 255   
        mask_half = F.interpolate(unseen_mask[None, None].float(), size=(ph // 2, pw // 2))[0, 0] > .5    
        keyframes.append((view, filled_half, mask_half))

Kp_half = Kp.clone()
Kp_half[:2] /= 2     
bake_opt = torch.optim.Adam([c_l], lr=.03)  # colors only 
for it in range(600):
    view, target, mask = keyframes[np.random.randint(len(keyframes))]
    rendered = render(view, Kp_half, pw // 2, ph // 2)
    # L1 error per pixel
    err = (rendered - target).abs().mean(-1) 
    loss = (err * mask).sum() / mask.sum()  
    bake_opt.zero_grad()
    loss.backward()
    # dont change gaussians backed by real footage
    c_l.grad[real] = 0    
    bake_opt.step()

def minimap(t):
    scale = 7.5   
    center_x, center_y = 480, 270  
    def to_px(point):
        return (int(center_x + point[0] * scale), int(center_y + point[1] * scale))
    img = np.full((540, 960, 3), (30, 90, 40), np.uint8)

    #pitch markings
    for line in pitch_lines():
        points = np.array([to_px(p) for p in line])
        cv2.polylines(img, [points], False, (220, 220, 220), 1, cv2.LINE_AA)

    #players at frame t
    for track_id, (track_frames, positions, _) in tracks.items():
        if not track_frames[0] <= t <= track_frames[-1]:
            continue
        pos = positions[t - track_frames[0]]
        if track_id == track:
            cv2.circle(img, to_px(pos), 7, (230, 40, 40), -1, cv2.LINE_AA)   # -1 thickness means filled
        else:
            cv2.circle(img, to_px(pos), 4, (240, 240, 240), -1, cv2.LINE_AA)

    # view cone
    look_angle = math.atan2(fwd[t, 1], fwd[t, 0])
    for side in (-1, 1):
        edge_angle = look_angle + side * math.radians(45)
        edge_end = eye[t] + 30 * np.array([math.cos(edge_angle), math.sin(edge_angle)])
        cv2.line(img, to_px(eye[t]), to_px(edge_end), (230, 40, 40), 1, cv2.LINE_AA)
       
    cv2.drawMarker(img, to_px(A[t]), (250, 220, 0), cv2.MARKER_TILTED_CROSS, 14, 2)
    return img

def label(img, text, wh, xy, s):
    img = cv2.resize(img, wh, interpolation=cv2.INTER_AREA)
    for c, th in (((0, 0, 0), 4), ((255, 255, 255), 2)):
        cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, s, c, th, cv2.LINE_AA)
    return img

def save(name, frames):
    with imageio.get_writer(OUT / f"{name}.mp4", fps=25, codec="libx264", quality=8, macro_block_size=8) as wr:
        for f in frames:
            wr.append_data(f)

# render every frame
psnr, psnr_bg = [], []                       
grid = []                                    
rgb, unseen, depth, views = [], [], [], []    # first-person outputs
with torch.no_grad():
    for t in range(T):
        # reconstruction from the broadcast camera, turn players to face that camera
        broadcast_players = players_at(t, C[t].cpu().numpy())
        recon = render(V[t], K[t], W, H, broadcast_players, broadcast=True)    
        broadcast_frame = torch.from_numpy(frames[t]).to(dev).float() / 255     
        sq_err = ((recon - broadcast_frame) ** 2).mean(-1)                   
        psnr.append(-10 * math.log10(sq_err.mean().item()))
        player_mask = F.interpolate(excl[t][None, None].float(), size=(H, W))[0, 0].bool()   
        psnr_bg.append(-10 * math.log10(sq_err[~player_mask].mean().item()))
        # first-person view
        view, eye_pos = pov_view(t)
        pov_players = players_at(t, eye_pos, skip=track)
        pov = render(view, Kp, pw, ph, pov_players)                 
        aux = render(view, Kp, pw, ph, pov_players, unseen=True)      
        rgb.append((pov.cpu().numpy() * 255).astype(np.uint8))
        unseen.append((aux[..., 0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))   # 0 = real footage, 255 = unseen
        depth_m = aux[..., 3].clamp(0, 65.535).cpu().numpy()                        
        depth.append((depth_m * 1000).astype(np.uint16) / 1000.)                       
        views.append(view.cpu().numpy().astype(float))                                  
        tile_broadcast = label(frames[t], "broadcast", (960, 540), (14, 34), .9)
        tile_recon = label((recon.cpu().numpy() * 255).astype(np.uint8), "3D Gaussians, broadcast camera", (960, 540), (14, 34), .9)
        tile_pov = label(rgb[t], f"first person, player {track}", (960, 540), (14, 34), .9)
        tile_map = label(minimap(t), "map", (960, 540), (14, 34), .9)
        top = np.hstack([tile_broadcast, tile_recon])
        bottom = np.hstack([tile_pov, tile_map])
        grid.append(np.vstack([top, bottom]))                        

save("pov", grid)
cv2.imwrite(str(OUT / "preview_pov.png"), grid[T // 2][..., ::-1])    # middle frame, cv2 writes BGR --> flip RGB
metrics.update(track=int(track), psnr_broadcast=float(np.mean(psnr)), psnr_background_only=float(np.mean(psnr_bg)))

# setup scoring with known pitch markings as dense 3D points and viewing ray of every fppov pixel
line_points = []
for line in pitch_lines(145, 41, float):  
    for start, end in zip(line[:-1], line[1:]): 
        seg_len = np.linalg.norm(end - start)
        n = max(int(seg_len / .05), 1) 
        steps = np.linspace(0, 1, n, endpoint=False)
        line_points.append(start + steps[:, None] * (end - start))
line_points = np.concatenate(line_points)
LP = np.column_stack([line_points, np.zeros(len(line_points))]) 
Kn = Kp.cpu().numpy().astype(float)

# viewing ray of every pixel in camera coordinates
u, v = np.meshgrid(np.arange(pw) + .5, np.arange(ph) + .5)
RAYS = np.stack([(u - pw / 2) / fpx, (v - ph / 2) / fpx, np.ones((ph, pw))], -1) 

def on_pitch(t):
    rotation = views[t][:3, :3]  
    translation = views[t][:3, 3] 
    cam_pos = -rotation.T @ translation  
    ray_dirs = RAYS @ rotation 
    # follow rays to the ground
    ray_z = ray_dirs[..., 2]
    ray_z = np.where(np.abs(ray_z) > 1e-9, ray_z, 1e-9)
    ground_depth = -cam_pos[2] / ray_z   
    hit = cam_pos + ground_depth[..., None] * ray_dirs 
    in_front = ground_depth > 0   
    inside_x = np.abs(hit[..., 0]) < 54.5  # + 2m margins 
    inside_y = np.abs(hit[..., 1]) < 36   
    return in_front & inside_x & inside_y

# calculate line recall, precision, f1 and flicker
def scores(video):
    kernel9 = np.ones((9, 9), np.uint8)
    f1s, recalls, precisions = [], [], []
    for t, frame in enumerate(video):
        h, w = frame.shape[:2]
        h, w = f.shape[:2]
        rotation, translation = views[t][:3, :3], views[t][:3, 3]
        cam_pts = LP @ rotation.T + translation 
        cam_pts = cam_pts[cam_pts[:, 2] > .5]
        proj = cam_pts @ Kn.T      
        uv = proj[:, :2] / cam_pts[:, 2:]  
        uv = np.round(uv * [w / pw, h / ph]).astype(int)
        in_frame = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        expected = np.zeros((h, w), np.uint8)
        expected[uv[in_frame, 1], uv[in_frame, 0]] = 1
        if expected.sum() < 50:
            continue 
        hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)
        grass = cv2.inRange(hsv, (30, 40, 30), (90, 255, 255))   
        near_grass = cv2.dilate(grass, np.ones((15, 15), np.uint8)) > 0 
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) 
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel9)
        bright_thin = tophat > 25
        unsaturated = hsv[..., 1] < 90  
        pitch = cv2.resize(on_pitch(t).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        detected = (bright_thin & unsaturated & near_grass).astype(np.uint8) & pitch
        recall = (expected & cv2.dilate(detected, kernel9)).sum() / expected.sum()
        precision = (detected & cv2.dilate(expected, kernel9)).sum() / max(detected.sum(), 1)
        f1 = 2 * recall * precision / max(recall + precision, 1e-6)
        f1s.append(f1)
        recalls.append(recall)
        precisions.append(precision)
    flicker = float(np.mean([np.abs(cur.astype(np.int16) - prev).mean() for cur, prev in zip(video[1:], video)]))
    return {
        "line_f1": float(np.mean(f1s)) if f1s else None,
        "line_recall": float(np.mean(recalls)) if recalls else None,
        "line_precision": float(np.mean(precisions)) if precisions else None,
        "flicker": flicker,
    }
    
metrics["render"] = scores(rgb)
del btgt, bexcl, keyframes, bake_opt, seg
torch.cuda.empty_cache()

# geometry-guided: SDXL inpaints what wasnt seen by any frame
prompt = ("first-person view from a professional football player's eyes during a match, green grass pitch with white "
          "line markings, packed stadium stands with spectators, floodlights, realistic broadcast photo")
guided = []
for t in range(T):
    pov_pil = Image.fromarray(rgb[t]).resize((1024, 576), Image.LANCZOS)   
    # inpaint mask
    mask = (unseen[t] > 127).astype(np.uint8) * 255
    mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
    # rebuild each pixel's 3D point from its depth
    rotation, translation = views[t][:3, :3], views[t][:3, 3]
    cam_pts = RAYS * depth[t][..., None]                   
    world_pts = (cam_pts - translation) @ rotation         
    on_ground = (depth[t] > 0) & (np.abs(world_pts[..., 2]) < .3)  
    mask[on_ground] = 0   

    if mask.mean() > 2:
        pov_pil = pipe(
            prompt,
            negative_prompt="cartoon, painting, blurry, text, watermark, distorted, deformed people",
            image=pov_pil,
            mask_image=Image.fromarray(mask).resize((1024, 576)),
            width=1024,
            height=576,
            strength=0.6,                                     
            num_inference_steps=25,
            guidance_scale=7,
            generator=torch.Generator("cuda").manual_seed(0),  
        ).images[0]
    filled = np.array(pov_pil.resize((pw, ph), Image.LANCZOS))  
    weight = cv2.GaussianBlur(mask, (0, 0), 3) / 255. 
    weight = weight * ~on_ground    
    weight = weight[..., None]          
    blended = weight * filled + (1 - weight) * rgb[t]
    guided.append(blended.round().astype(np.uint8))

del pipe
torch.cuda.empty_cache()
save("guided", guided)
metrics["guided"] = scores(guided)

# baseline: LTX-Video image-to-video from the first broadcast frame, no geometry
vp = LTXImageToVideoPipeline.from_pretrained("Lightricks/LTX-Video", tokenizer=T5TokenizerFast.from_pretrained("google-t5/t5-base"), torch_dtype=torch.bfloat16)
vp.enable_model_cpu_offload()
out = vp(image=Image.open(clip[0]).convert("RGB"), prompt=prompt.replace("realistic broadcast photo", "the camera moves with the player, realistic video"),
         negative_prompt="worst quality, inconsistent motion, blurry, jittery, distorted", width=1024, height=576,
         num_frames=min(T - (T - 1) % 8, 97), num_inference_steps=40, generator=torch.Generator("cuda").manual_seed(0)).frames[0]
baseline = [np.array(f.resize((pw, ph), Image.LANCZOS)) for f in out]
save("baseline", baseline)
metrics["baseline"] = scores(baseline)
comp = []
for t in range(len(baseline)): 
    tile_render = label(rgb[t], "Gaussian render", (640, 360), (10, 28), .7)
    tile_guided = label(guided[t], "geometry-guided", (640, 360), (10, 28), .7)
    tile_baseline = label(baseline[t], "video generation only", (640, 360), (10, 28), .7)
    comp.append(np.hstack([tile_render, tile_guided, tile_baseline])) 
save("compare", comp)
cv2.imwrite(str(OUT / "preview.png"), comp[len(comp) // 2][..., ::-1])
json.dump(metrics, open(OUT / "metrics.json", "w"), indent=1)
print(metrics)
