"""Training data for surface_recon.py from a turn-scan root: every usable camera frame with its object pose, background,
labels and pixels.
Frame sources
  - station sweeps: <sK>/video/index.json (capture_video_sweep: all frames, all exposure passes) if present, else
    <sK>/frames/index.json (snapshots). Pose = bed Z + plate tilt + registration (to_s0_chain.json); one pose group
    per station (the trainer learns a correction per group).
  - push videos: <root>/push{K+1}/video/index.json (push_video.py), the object moving from station K's pose. Pose per
    frame = station K's pose with the push motion undone: live tracking (push_log.json) where it is valid, then
    interpolated by travel to the registered end pose (s{K+1}/to_s{K}.json); frames after the push use the end pose.
    One pose group per frame (the trainer adds temporal smoothness). The toolhead, its housing and the X gantry are
    masked out by projecting boxes at the logged toolhead position.
Backgrounds: empty-plate photo at the same bed Z (and exposure, for video: data/scans/empty_plate_video), else the
nearest snapshot (data/scans/empty_plate, push Z: data/scans/empty_plate_push) brightness-matched; none -> the pixel
only constrains colour where the object is (flag nobg).
Labels: 1 object / 0 background / 255 unknown (silhouette vs the background; unknown without one). sat = any channel
>= 250 (blown out: no colour loss). Pixel budget: frames keep at most budget / n_frames ROI pixels (random).
usage (normally called by surface_recon.py): python recon_data.py <root> <out.pt> [--budget 150e6]"""
import os, sys, json, glob
import numpy as np, cv2, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cam
from carve_multi import Station, par, HERE, pockets, tt_shade, DARK_T
SHADE_UNSURE = os.environ.get("U1_SHADE_UNSURE", "0") == "1"
from scipy.ndimage import binary_dilation, distance_transform_edt, binary_fill_holes

CLOSE_MM = float(os.environ.get("U1_HULL_CLOSE_MM", "10"))
def close_hull(occ, vs, r=None):
    """2026-11-19 plush_tt2 ("holes in random spots in the middle of a normal easy to see face"): the NeuS init starts
    from the hull and the free-space loss keeps the surface within 3 mm of it, so every wrongly carved tunnel (a black
    eye or white fur that matched the background behind it) became a forced hole. The hull is closed with an r-mm ball
    (tunnels and notches up to ~2r wide) and its cavities filled for these two uses; NeuS opens a gap only where the
    photos show one. The carve itself (planning, clearance) is unchanged."""
    r = CLOSE_MM if r is None else r
    if r <= 0: return occ
    pad = int(np.ceil(r / vs)) + 2; o = np.pad(occ, pad)
    D = distance_transform_edt(~o) * vs <= r                    # dilation by r
    C = distance_transform_edt(D) * vs > r                       # then erosion by r
    C = binary_fill_holes(C | o)[pad:-pad, pad:-pad, pad:-pad]
    print(f"hull for NeuS: closed with {r:g} mm, voxels {int(occ.sum())} -> {int(C.sum())}", flush=True)
    return C

EMPTY = os.path.join(HERE, "..", "data", "scans", "empty_plate")
EMPTY_VIDEO = os.path.join(HERE, "..", "data", "scans", "empty_plate_video")
EMPTY_PUSH = os.path.join(HERE, "..", "data", "scans", "empty_plate_push")
HEAD_BOXES = [(-6, 6, -6, 6, 0, 11.5), (-30, 30, -32, 25, 11.5, 75)]  # hotend; housing + carriage (nozzle-relative)
GANTRY = (-35, 40, 30, 110)  # X gantry: full bed width, toolhead y + (-35..40), 30..110 above the nozzle

class Backgrounds:
    """empty-plate images by (z, exposure multiplier)."""
    def __init__(self):
        self.sets = []  # (dir, entries)
        for d, sub in ((EMPTY_VIDEO, "video"), (EMPTY, "frames"), (EMPTY_PUSH, "frames")):
            f = os.path.join(d, sub, "index.json")
            if os.path.exists(f): self.sets.append((os.path.join(d, sub), json.load(open(f))))
        self.cache = {}
    def get(self, z, mult=1.0, img=None):
        best = None
        for d, ents in self.sets:
            for e in ents:
                dz = abs(e["z"] - z); dm = abs(e.get("exp_mult", 1.0) - mult)
                if dz <= 0.3 and (best is None or (dm, dz) < best[0]): best = ((dm, dz), os.path.join(d, e["file"]))
        if best is None: return None
        p = best[1]
        if p not in self.cache:
            if len(self.cache) > 64: self.cache.clear()
            self.cache[p] = cv2.imread(p)
        bg = self.cache[p]
        if img is not None:  # brightness match (exposure differences / auto exposure)
            g = np.median(img) / max(np.median(bg), 1); bg = np.clip(bg.astype(np.float32) * g, 0, 255).astype(np.uint8)
        return bg

def rigid2(theta_deg, shift):
    c, s = np.cos(np.radians(theta_deg)), np.sin(np.radians(theta_deg)); return np.array([[c, -s], [s, c]]), np.asarray(shift, float)

def frame_M(st, z, motion=None):
    """3x4 world (chassis) -> s0 for station st at bed Z z; motion = (R2, c2): object moved by x' = R2 x + c2 (bed xy)."""
    A = np.array([[1, 0, 0], [0, 1, 0], [-st.coef[0], -st.coef[1], 1.0]]); a0 = np.array([0, 0, -st.coef[2]])
    Ms = np.c_[A, A @ (z * st.mv) + a0]  # world -> station coords (x, y, height)
    if motion is not None:
        R2, c2 = motion; U = np.eye(3); U[:2, :2] = R2.T; u = np.zeros(3); u[:2] = -R2.T @ c2  # undo the motion
        Ms = np.c_[U @ Ms[:, :3], U @ Ms[:, 3] + u]
    return np.c_[st.R @ Ms[:, :3], st.R @ Ms[:, 3] + st.t]

def head_mask(x, y, shape=(cam.H, cam.W), dil=21, gantry=True):
    m = np.zeros(shape, np.uint8)
    boxes = [(x + b[0], x + b[1], y + b[2], y + b[3], b[4], b[5]) for b in HEAD_BOXES] + ([(0, 300, y + GANTRY[0], y + GANTRY[1], GANTRY[2], GANTRY[3])] if gantry else [])
    for x0, x1, y0, y1, z0, z1 in boxes:
        P = np.array([[xx, yy, zz] for xx in (x0, x1) for yy in (y0, y1) for zz in (z0, z1)], float)
        if x1 - x0 > 100: P = np.array([[xx, yy, zz] for xx in np.linspace(x0, x1, 7) for yy in (y0, y1) for zz in (z0, z1)])
        u, dep = cam.project(par, P)
        if (dep > 1).all():
            hp = clip_poly(cv2.convexHull(u.astype(np.float32)).reshape(-1, 2).astype(np.float64), -60, -60, shape[1] + 60, shape[0] + 60)
            if len(hp) >= 3: cv2.fillConvexPoly(m, np.round(hp).astype(np.int32), 1)
    return cv2.dilate(m, np.ones((dil, dil), np.uint8))

def clip_poly(P, x0, y0, x1, y1):
    """convex polygon clipped to a rectangle (Sutherland-Hodgman). The gantry box projects to polygons with vertices
    ~1e5 px off the image; filling those took 0.2 s per mask (34 s of every stroke plan); clipped: ~1 ms, same pixels."""
    for ax, lim, keep_lo in ((0, x0, True), (0, x1, False), (1, y0, True), (1, y1, False)):
        if not len(P): break
        Q = []
        for i in range(len(P)):
            a, b = P[i - 1], P[i]; ina = a[ax] >= lim if keep_lo else a[ax] <= lim; inb = b[ax] >= lim if keep_lo else b[ax] <= lim
            if ina != inb:
                t = (lim - a[ax]) / (b[ax] - a[ax]); Q.append(a + t * (b - a))
            if inb: Q.append(b)
        P = np.array(Q)
    return P

def push_motion(root, k, plog, ents, L):
    """per frame (R2, c2) of the object motion during push k -> k+1, in station k's bed coords."""
    reg = json.load(open(os.path.join(root, f"s{k+1}", f"to_s{k}.json"))); R, t = np.array(reg["R"]), np.array(reg["t"])
    # registration maps s{k+1} coords to s{k} coords: X_k = R X_{k+1} + t  -> motion X_{k+1} = R^T (X_k - t)
    Rend, cend = R[:2, :2].T, -R[:2, :2].T @ t[:2]
    d = np.array(plog["dir"]); p0 = np.array(plog["start"])
    s_fr = np.array([(np.array([e["x"], e["y"]]) - p0) @ d for e in ents]); t_fr = np.array([e["t"] for e in ents])
    tr = {e["i"]: e["pose"] for e in plog["log"] if e["pose"] and e["tracked"] >= 30}
    i_end = int(np.argmax(s_fr)); out = []; last = None
    for j, e in enumerate(ents):
        if j > i_end: out.append((Rend, cend)); continue
        if e["k"] in tr:
            M = np.array(tr[e["k"]]["M"]); last = (j, M); out.append((M[:, :2], M[:, 2])); continue
        if last is None: out.append((np.eye(2), np.zeros(2))); continue
        j0, M0 = last; s0, s1 = s_fr[j0], s_fr[i_end]; w = 0.0 if s1 <= s0 else float(np.clip((s_fr[j] - s0) / (s1 - s0), 0, 1))
        th0 = np.arctan2(M0[1, 0], M0[0, 0]); th1 = np.arctan2(Rend[1, 0], Rend[0, 0]); dth = (th1 - th0 + np.pi) % (2 * np.pi) - np.pi
        th = th0 + w * dth; c = (1 - w) * M0[:, 2] + w * cend; out.append((np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]), c))
    return out

def prepare(root, out, budget=150e6, seed=0, frame_step=1):
    """frame_step: keep every n-th video frame of each station pass (fast mode: 3; frames ~0.5 mm of bed Z apart)."""
    rng = np.random.default_rng(seed); bgs = Backgrounds()
    ks = sorted(int(os.path.basename(d)[1:]) for d in glob.glob(os.path.join(root, "s[0-9]*")) if os.path.exists(os.path.join(d, "to_s0_chain.json")))
    st = {k: Station(os.path.join(root, f"s{k}"), EMPTY) for k in ks}
    h = np.load(os.path.join(root, "carve", "hull_voxels.npz")); occ, org, vs = h["occ"], np.array(h["origin"], float), float(h["voxel"])
    occ = close_hull(occ, vs)
    P = (np.argwhere(occ) + 0.5) * vs + org; lo, hi = P.min(0), P.max(0); ctr = (lo + hi) / 2; ctr[2] = 0.0
    guard = binary_dilation(occ, iterations=int(round(3.0 / vs))); roi_occ = binary_dilation(occ, iterations=int(round(5.0 / vs)))
    Pr = (np.argwhere(roi_occ[::2, ::2, ::2]) * 2 + 1.0) * vs + org
    # ---- frame list
    F = []  # dict(path, M, pg (pose group), ag (appearance group), z, mult, head (x, y) or None, st)
    app_names, pose_kind, smooth = [], [], []
    for k in ks:
        s = st[k]; vi = os.path.join(s.sd, "video", "index.json")
        if os.path.exists(vi):
            ents = json.load(open(vi)); pg = len(pose_kind); pose_kind.append(("station", k))
            for p, m in sorted({(e["pass"], e["exp_mult"]) for e in ents}):  # flash frames: own appearance group
                ag = len(app_names); app_names.append(f"s{k}_pass{p}" + ("" if m == 1.0 else f"_x{m:g}"))
                F += [dict(path=os.path.join(s.sd, "video", e["file"]), M=frame_M(s, e["z"]), pg=pg, ag=ag, z=e["z"], mult=e["exp_mult"], head=None, k=k)
                      for e in [e for e in ents if e["pass"] == p and e["exp_mult"] == m][::frame_step]]
        else:
            pg = len(pose_kind); pose_kind.append(("station", k)); ag = len(app_names); app_names.append(f"s{k}")
            F += [dict(path=fimg, M=frame_M(s, z), pg=pg, ag=ag, z=z, mult=1.0, head=None, k=k, emp=femp) for (z, fimg, femp) in s.fr]
            bj = os.path.join(s.sd, "frames", "brackets.json")   # exposure brackets (capture_step_sweep --brackets)
            if os.path.exists(bj):
                be = json.load(open(bj)); emp = {round(z, 2): femp for (z, _, femp) in s.fr}
                for m in sorted({e["exp_mult"] for e in be}):
                    agb = len(app_names); app_names.append(f"s{k}_x{m:g}")
                    F += [dict(path=os.path.join(s.sd, "frames", e["file"]), M=frame_M(s, e["z"]), pg=pg, ag=agb, z=e["z"], mult=m, head=None, k=k,
                               emp=emp.get(round(e["z"], 2))) for e in be if e["exp_mult"] == m and round(e["z"], 2) in emp]
        pd = os.path.join(root, f"push{k+1}")
        if (k + 1) in ks and os.path.exists(os.path.join(pd, "video", "index.json")) and os.path.exists(os.path.join(root, f"s{k+1}", f"to_s{k}.json")):
            ents = [e for e in json.load(open(os.path.join(pd, "video", "index.json"))) if e.get("s", 0.0) is not None]  # toolhead position known
            plog = json.load(open(os.path.join(pd, "push_log.json")))
            mot = push_motion(root, k, plog, ents, plog.get("latency_s", 0.0)); ag = len(app_names); app_names.append(f"push{k+1}")
            first = len(pose_kind)
            for e, m in zip(ents, mot):
                pg = len(pose_kind); pose_kind.append(("push", k + 1))
                if pg > first: smooth.append((pg - 1, pg))
                F.append(dict(path=os.path.join(pd, "video", e["file"]), M=frame_M(s, e["z"], m), pg=pg, ag=ag, z=e["z"], mult=1.0, head=(e["x"], e["y"]), k=k))
    print(f"{len(F)} frames, {len(pose_kind)} pose groups, {len(app_names)} appearance groups", flush=True)
    # ---- pixels
    uu, vv = np.meshgrid(np.arange(cam.W), np.arange(cam.H)); pix = np.c_[uu.ravel(), vv.ravel()].astype(np.float64)
    r = cv2.undistortPoints(pix.reshape(-1, 1, 2), cam.K(par), np.array(par["dist"])).reshape(-1, 2)
    D = np.c_[r, np.ones(len(r))] @ cam.rot(par["ypr"]); D /= np.linalg.norm(D, axis=1, keepdims=True)
    cap = int(budget / max(len(F), 1)); cols = {c: [] for c in ("f", "u", "v", "rgb", "bg", "lab", "flag")}; bright = np.zeros(len(F))
    # 2026-11-18 speed-up: frames in threads (OpenCV releases the GIL), ROI projection on the GPU; per-frame random
    # streams so the result does not depend on the thread order (owl, 983 frames: 13 min single-threaded)
    try:
        import torch as _t; Prg = _t.from_numpy(Pr.astype(np.float32)).to("cuda") if _t.cuda.is_available() else None
    except Exception: Prg = None
    from gpu import mm
    def one(fi):
        fr = F[fi]; img = cv2.imread(fr["path"]); s = st[fr["k"]]
        if img is None: return fi, None
        rng_f = np.random.default_rng([seed, fi])
        Minv = np.linalg.inv(np.r_[fr["M"], [[0, 0, 0, 1]]])[:3]
        if Prg is not None:
            A = _t.tensor(Minv, dtype=_t.float32, device="cuda"); uu_, dd_ = cam.project_torch(par, mm(Prg, A[:, :3].T) + A[:, 3])
            ui = _t.round(uu_).long(); okg = (dd_ > 0) & (ui[:, 0] >= 0) & (ui[:, 0] < cam.W) & (ui[:, 1] >= 0) & (ui[:, 1] < cam.H)
            uo = ui[okg].cpu().numpy()
        else:
            u, dep = cam.project(par, Pr @ Minv[:, :3].T + Minv[:, 3]); ui = np.round(u).astype(int)
            ok = (dep > 0) & (ui[:, 0] >= 0) & (ui[:, 0] < cam.W) & (ui[:, 1] >= 0) & (ui[:, 1] < cam.H); uo = ui[ok]
        roi = np.zeros((cam.H, cam.W), np.uint8); roi[uo[:, 1], uo[:, 0]] = 1; roi = cv2.dilate(roi, np.ones((17, 17), np.uint8)) & s.plate_mask(fr["z"])
        if fr["head"] is not None: roi &= 1 - head_mask(*fr["head"])
        if getattr(s, "tt", False) and fr.get("emp"):  # turntable: this frame's own empty-table background
            bg = cv2.imread(fr["emp"]); gg = np.median(img) / max(np.median(bg), 1); bg = np.clip(bg.astype(np.float32) * gg, 0, 255).astype(np.uint8)
        else: bg = bgs.get(fr["z"], fr["mult"], img)
        if bg is not None:
            sil = s.silhouette(img, bg, 28.0, 1); lab = np.full(sil.shape, 255, np.uint8)
            lab[cv2.erode(sil, np.ones((5, 5), np.uint8)) > 0] = 1; lab[cv2.dilate(sil, np.ones((9, 9), np.uint8)) == 0] = 0
            # 2026-11-19 plush_tt2: a pocket enclosed by the object (black eye on the black chassis, white fur on the grey
            # wall) is unknown, not background. (Labelled object instead, the cup came out 1.2 mm fat and the plush no better.)
            lab[cv2.dilate(pockets(sil > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0] = 255
            if SHADE_UNSURE and getattr(s, "tt", False):   # neutral darkening (shadow on the back wall?): unknown, not object
                lab[(lab == 1) & tt_shade(img, bg)] = 255
            if DARK_T > 0 and getattr(s, "tt", False):   # dark-on-dark background (carve_multi.tt_silhouette): unknown, not free
                _, U_ = s.silhouette_u(img, bg, 28.0, 1); lab[(lab == 0) & (U_ == 2)] = 255
        else: lab = np.full((cam.H, cam.W), 255, np.uint8)
        yy, xx = np.nonzero(roi)
        if len(xx) > cap: sel = rng_f.choice(len(xx), cap, replace=False); yy, xx = yy[sel], xx[sel]
        px = img[yy, xx]; flag = (px.max(1) >= 250).astype(np.uint8) | (np.uint8(2) if bg is None else np.uint8(0))
        return fi, dict(bright=float(np.mean(img)), f=np.full(len(xx), fi, np.int32), u=xx.astype(np.int16), v=yy.astype(np.int16), rgb=px[:, ::-1],
                        bg=bg[yy, xx][:, ::-1] if bg is not None else np.zeros((len(xx), 3), np.uint8), lab=lab[yy, xx], flag=flag)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(int(os.environ.get("U1_PREP_THREADS", "10"))) as ex:
        for fi, r_ in ex.map(one, range(len(F))):
            if r_ is None: continue
            bright[fi] = r_.pop("bright")
            for c in cols: cols[c].append(r_[c])
            if fi % 100 == 0: print(f"frame {fi}/{len(F)}: {sum(len(x) for x in cols['f'])} pixels", flush=True)
    # appearance gain init: brightness of each group relative to the station's first group
    ag = np.array([f["ag"] for f in F]); gain0 = np.zeros(len(app_names))
    for a_, nm in enumerate(app_names):
        if "_x" in nm and "_pass" not in nm:   # step-sweep bracket group vs its station's normal frames
            ref = app_names.index(nm.split("_x")[0]); gain0[a_] = np.log(max(bright[ag == a_].mean(), 1) / max(bright[ag == ref].mean(), 1)); continue
        if "_pass" in nm and not nm.endswith("_pass0"):
            ref = app_names.index(nm.split("_pass")[0] + "_pass0"); gain0[a_] = np.log(max(bright[ag == a_].mean(), 1) / max(bright[ag == ref].mean(), 1))
    sdf = (distance_transform_edt(~occ) - distance_transform_edt(occ)) * vs
    data = dict(version=3, frame_step=frame_step, budget=budget, ks=ks, ctr=ctr, lo=lo - 6, hi=hi + 6, D=torch.from_numpy(D.astype(np.float32)), C=np.array(par["pos"]),
                M=np.array([f["M"] for f in F]), pg=np.array([f["pg"] for f in F]), ag=ag, fz=np.array([f["z"] for f in F]),
                names=[f["path"] for f in F], pose_kind=pose_kind, app_names=app_names, app_gain0=gain0, smooth=np.array(smooth, int).reshape(-1, 2),
                org=org, vs=vs, hull_sdf=torch.from_numpy(sdf.astype(np.float32)), guard=torch.from_numpy(guard),
                **{c: torch.from_numpy(np.concatenate(v)) for c, v in cols.items()})
    torch.save(data, out); print("pixels", len(data["f"]), "frames", len(F), "->", out, flush=True); return data

if __name__ == "__main__":
    a = sys.argv; prepare(a[1], a[2], float(a[a.index("--budget") + 1]) if "--budget" in a else 150e6)
