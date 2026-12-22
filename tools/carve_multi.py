"""Multi-station visual hull: one voxel grid in the s0 frame, carved by the silhouettes of every registered station.
Silhouette = (bright or clearly coloured, as in scan_sweep) AND (differs from the empty-plate photo at the same bed Z),
inside the plate outline. A voxel is removed by station k if it projects to background in >= 25% of the frames that
see it, or if it lies below the plate in that station (the object rests on the plate). Colours: per vertex from the
station that sees it most head-on and unoccluded (depth buffer).
usage: python carve_multi.py <root> [--voxel 0.6] [--dil 5] [--empty <empty_plate_dir>] [--stations 0,1,2] [--diff 28]"""
import os, sys, json, glob
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__)); import cam
from scipy.ndimage import label, binary_closing
HERE = os.path.dirname(os.path.abspath(__file__))
par = cam.load(os.environ.get("U1_CAMERA") or os.path.join(HERE, "..", "data", "camera_u1.json"))  # turntable scans: U1_CAMERA=data/camera_u1_turntable.json
BED = np.array([[0, 0], [270, 0], [270, 270], [0, 270]], float)

def arg(a, k, d): return type(d)(a[a.index(k) + 1]) if k in a else d

class Station:
    def __init__(self, sd, empty_dir):
        # turntable scans (hardware/turntable/tt_build.py): per-station empty-turntable backgrounds in <sd>/bg, same
        # table angle and bed Z; the whole frame is usable (the scene is static apart from the object)
        self.tt = os.path.exists(os.path.join(sd, "bg", "frames", "index.json"))
        if self.tt: empty_dir = os.path.join(sd, "bg")
        self.sd = sd; v = np.load(os.path.join(sd, "voxels.npz")); self.mv, self.coef = v["mv"], v["coef"]
        ch = json.load(open(os.path.join(sd, "to_s0_chain.json"))); self.R, self.t = np.array(ch["R"]), np.array(ch["t"])
        idx = json.load(open(os.path.join(sd, "frames", "index.json")))
        ei = json.load(open(os.path.join(empty_dir, "frames", "index.json"))); ez = np.array([e["z"] for e in ei])
        near = lambda z: int(np.argmin(np.abs(ez - z)))  # nearest empty-plate frame; video frames have non-integer Z
        self.fr = [(e["z"], os.path.join(sd, "frames", e["file"]), os.path.join(empty_dir, "frames", ei[near(e["z"])]["file"]))
                   for e in idx if abs(ez[near(e["z"])] - e["z"]) <= 0.3]
    def to_b(self, Q): return np.c_[Q[:, 0], Q[:, 1], Q[:, 2] + np.c_[Q[:, :2], np.ones(len(Q))] @ self.coef]
    def from_s0(self, X): return (X - self.t) @ self.R  # s0 -> this station (x, y, height)
    def plate_mask(self, z):
        if self.tt:
            m = np.zeros((cam.H, cam.W), np.uint8); m[8:-8, 8:-8] = 1; return m
        pts = self.to_b(np.c_[np.concatenate([np.linspace(BED[k], BED[(k + 1) % 4], 30) for k in range(4)]), np.zeros(120)]) - z * self.mv
        m = np.zeros((cam.H, cam.W), np.uint8); cv2.fillPoly(m, [cam.project(par, pts)[0].astype(np.int32)], 1)
        return cv2.erode(m, np.ones((9, 9), np.uint8))
    def silhouette(self, img, emp, diff_thr, dil):
        if self.tt: return tt_silhouette(img, emp, diff_thr, dil)
        b1, b0 = cv2.GaussianBlur(img, (5, 5), 0).astype(np.float32), cv2.GaussianBlur(emp, (5, 5), 0).astype(np.float32)
        g = np.median(b1) / max(np.median(b0), 1); d = np.abs(b1 - b0 * g).max(2)  # exposure-normalised colour difference
        hsv = cv2.cvtColor(cv2.medianBlur(img, 5), cv2.COLOR_BGR2HSV)
        col = (hsv[:, :, 2] > 95) | ((hsv[:, :, 1] > 60) & (hsv[:, :, 2] > 45))
        M = (col & (d > diff_thr)).astype(np.uint8)
        M = cv2.morphologyEx(M, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); M = cv2.morphologyEx(M, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        return cv2.dilate(M, np.ones((dil, dil), np.uint8)) if dil > 1 else M
    def silhouette_u(self, img, emp, diff_thr, dil):
        """(object mask, unsure-background mask): unsure pixels neither carve nor count as background (tt_silhouette)"""
        if self.tt: return tt_silhouette(img, emp, diff_thr, dil, unsure=True)   # unsure mask: 1 = unsure, 2 = dark-on-dark
        M = self.silhouette(img, emp, diff_thr, dil); return M, pockets(M > 0).astype(np.uint8)

DARK_T = float(os.environ.get("U1_DARK_T", "0"))  # dark-on-dark threshold (max channel, both photos); 0 = off

def tt_silhouette(img, emp, diff_thr, dil, ncc_thr=0.5, w=7, unsure=False, sure_d=10.0, band=0):
    """turntable: object where the marker pattern of the empty reference is gone (normalised cross-correlation, a
    shadow keeps it), and in untextured background where the colour differs (sim_occlusion.py, 2026-11-16)"""
    b1, b0 = cv2.GaussianBlur(img, (5, 5), 0).astype(np.float32), cv2.GaussianBlur(emp, (5, 5), 0).astype(np.float32)
    # brightness/colour gain per channel from pixels that match the reference (2026-11-17 plush: a big coloured object
    # moves the auto exposure + white balance; the whole-frame median ratio was off by up to 17%)
    s1, s0 = b1[::4, ::4].reshape(-1, 3), b0[::4, ::4].reshape(-1, 3); ok = s0.min(1) > 25; g = np.ones(3, np.float32)
    for _ in range(3):
        g = np.array([np.median(s1[ok, c] / s0[ok, c]) for c in range(3)], np.float32)
        ok = (s0.min(1) > 25) & (np.abs(s1 - s0 * g).max(1) < 0.6 * diff_thr + 0.04 * s0.max(1))
    d = np.abs(b1 - b0 * g).max(2)
    F_ = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32); R_ = cv2.cvtColor(emp, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bx = lambda a: cv2.boxFilter(a, -1, (w, w)); mf, mr = bx(F_), bx(R_)
    vf = bx(F_ * F_) - mf ** 2; vr = bx(R_ * R_) - mr ** 2; cv = bx(F_ * R_) - mf * mr
    ncc = cv / np.sqrt(np.maximum(vf, 1) * np.maximum(vr, 1)); tex = vr > 60
    dm = d > diff_thr
    if os.environ.get("U1_TT_LIGHT") == "1":
        # 2026-11-17 plush: a big object shades the back wall and bounces coloured light onto the white holder. A pure
        # lighting change keeps the colour; count untextured differences only with a colour change or a > 1.8x
        # brightness change.
        L1, L0 = b1.sum(2) + 1, (b0 * g).sum(2) + 1
        cd = np.abs(b1 / L1[..., None] - (b0 * g) / L0[..., None]).max(2) * 3
        dm &= ((cd > 0.12) & (np.maximum(L1, L0) > 150)) | (np.abs(np.log(L1 / L0)) > 0.6)
    M = np.where(tex, ncc < ncc_thr, dm).astype(np.uint8)
    M = cv2.morphologyEx(M, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))   # 5 px: drops thin edge lines (sub-px shifts of belts/rails)
    M = cv2.morphologyEx(M, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    Md = cv2.dilate(M, np.ones((dil, dil), np.uint8)) if dil > 1 else M
    if not unsure: return Md
    # 2026-11-19 plush_tt2 ("holes in random spots in the middle of a normal easy to see face"): background is CERTAIN
    # only where the reference's pattern is seen (textured, NCC) or the colour matches closely (untextured, d < sure_d).
    # Untextured pixels with a middling difference (white fur vs the grey back wall: d median 20; the lighting rule
    # above also drops white/black fur) and every pocket enclosed by the object (black eye patch on the black chassis:
    # d ~4, no colour test can tell) are UNSURE: never carved, 'unknown' in the NeuS labels. Only within band px of the
    # object (~7 mm): farther out a middling difference is the object's shade / bounce light on the chassis (18% of
    # the frame was unsure without the band).
    # band=0 (default since the cup test): the band also grew around false-object areas (library background vs a
    # different toolhead/gantry state) and left the cup's hull fat, 0.66 -> 0.89-1.21 mm. Pockets alone stay unsure.
    U = pockets(M > 0)
    if band > 0:
        near = cv2.dilate(M, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))) > 0
        U |= ~tex & (d >= sure_d) & (M == 0) & near
    U = (U & (Md == 0)).astype(np.uint8)
    if DARK_T > 0:
        # 2026-11-20 owl ("still some strangeness ... keep looking into every part"): its black wing tips read as
        # background wherever they sat in front of the black chassis (the bed sweep moves the chassis behind them), the
        # >= 25% rule carved the tips away, and NeuS grew ragged sheets in the gap. Dark object on a dark plain
        # background: no colour test can tell. Marked 2 ('dark-on-dark' background): the carve counts it only where this
        # station's confident pixels never saw object there (main()), NeuS labels it unknown.
        U[(U == 0) & (Md == 0) & ~tex & (b0.max(2) * g.max() < DARK_T) & (b1.max(2) < DARK_T)] = 2
    return Md, U

def tt_shade(img, emp, diff_thr=28.0, w=7):
    """untextured background pixels whose only difference from the empty-table photo is a neutral DARKENING (no colour
    change): the object's shadow on the back wall, or a dark neutral part of the object in front of a lighter neutral
    wall -- one view cannot tell them apart. 2026-11-20 owl + purple plush: the shadow patches touching the silhouette
    (wing, legs) were labelled object for NeuS and grew ragged flaps toward them."""
    b1, b0 = cv2.GaussianBlur(img, (5, 5), 0).astype(np.float32), cv2.GaussianBlur(emp, (5, 5), 0).astype(np.float32)
    s1, s0 = b1[::4, ::4].reshape(-1, 3), b0[::4, ::4].reshape(-1, 3); ok = s0.min(1) > 25; g = np.ones(3, np.float32)
    for _ in range(3):
        g = np.array([np.median(s1[ok, c] / s0[ok, c]) for c in range(3)], np.float32)
        ok = (s0.min(1) > 25) & (np.abs(s1 - s0 * g).max(1) < 0.6 * diff_thr + 0.04 * s0.max(1))
    R_ = cv2.cvtColor(emp, cv2.COLOR_BGR2GRAY).astype(np.float32); mr = cv2.boxFilter(R_, -1, (w, w))
    tex = cv2.boxFilter(R_ * R_, -1, (w, w)) - mr ** 2 > 60
    L1, L0 = b1.sum(2) + 1, (b0 * g).sum(2) + 1
    cd = np.abs(b1 / L1[..., None] - (b0 * g) / L0[..., None]).max(2) * 3
    return ~tex & (L1 < L0) & ~((cd > 0.12) & (np.maximum(L1, L0) > 150))

def pockets(M):
    """background regions enclosed by the silhouette (not touching the frame edge). 2026-11-19 plush_tt2: the black eye
    patches and some white fur matched the background behind them; each such pocket carved a straight tunnel through
    the object (hull: ~2700 tunnels). A real opening (a cup handle) is a pocket too; it is left to the NeuS photometric
    loss (composited over the empty-table photo), not carved: a two-station vote still carved the eyes (the same patch
    is a pocket from several angles)."""
    # enclosure by the object itself, not by thin false-object lines: opened with a 15 px disc first (cup_tt_v2: a
    # noise rim along the white toolhead's edge closed off the white lid-on-toolhead area -> unknown -> strands)
    Mo = cv2.morphologyEx(M.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    n, lab = cv2.connectedComponents((Mo == 0).astype(np.uint8), connectivity=4)   # label 0 = the object
    ok = np.ones(n, bool); ok[0] = False; ok[np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])] = False
    return ok[lab] & (M == 0)

def depth_free(s, Vb, win=12, cell=12, m0=5.0):
    """space in front of the station's scanned points (2026-11-15), for the single-view 'likely' hull ONLY. Silhouettes
    from one fixed camera leave the hull smeared ~60 mm toward the camera (clown s0: the glossy plate's reflection of
    the object is in the silhouette; the planner pushed that phantom, 6 probes met nothing). Each scan point is visible
    at the frame its track starts (f0); per such frame, a coarse depth map (12 px cells, nearest point per cell) from
    the points whose tracks start within +-win frames. A voxel (bed frame Vb) is free if it lies in front of the
    nearest point in its 3x3 / 7x7 / 13x13-cell neighbourhood by m0 / m0+5 / m0+13 mm.
    Clown s0: camera-side extent 72 -> 12.6 mm (= the scan points). NOT safe as a clearance hull: next to the
    silhouette edge the neighbourhood holds plate points far behind the object, and untextured parts in front of
    textured ones get cut (clown_auto checked against its NeuS mesh: 10-27% of the true surface per station)."""
    from scipy.ndimage import minimum_filter
    pf = os.path.join(s.sd, "points.npz"); free = np.zeros(len(Vb), bool)
    if not os.path.exists(pf): return free
    p = np.load(pf); P, f0, Zf = p["P"], p["f0"], p["Zf"]; Pb = s.to_b(P); gh, gw = cam.H // cell + 1, cam.W // cell + 1
    for f in np.unique(f0):
        z = Zf[f]; u, dp = cam.project(par, Pb[np.abs(f0 - f) <= win] - z * s.mv)
        ok = (dp > 0) & (u[:, 0] >= 0) & (u[:, 0] < cam.W) & (u[:, 1] >= 0) & (u[:, 1] < cam.H); u, dp = u[ok], dp[ok]
        if len(dp) < 10: continue
        c = (u // cell).astype(int); D = np.full((gh, gw), np.inf); np.minimum.at(D, (c[:, 1], c[:, 0]), dp)
        uv, dv = cam.project(par, Vb - z * s.mv); q = np.floor(uv / cell).astype(int)
        inb = (q[:, 0] >= 0) & (q[:, 0] < gw) & (q[:, 1] >= 0) & (q[:, 1] < gh) & (dv > 0)
        for size, mg in ((3, m0), (7, m0 + 5), (13, m0 + 13)):
            Dm = minimum_filter(D, size); Dv = np.full(len(Vb), -np.inf); Dv[inb] = Dm[q[inb, 1], q[inb, 0]]
            free |= np.isfinite(Dv) & (dv < Dv - mg)
    return free

def main():
    a = sys.argv; root = a[1]; vs = arg(a, "--voxel", 0.6); dil = arg(a, "--dil", 5); dthr = arg(a, "--diff", 28.0)
    empty = arg(a, "--empty", os.path.join(HERE, "..", "data", "scans", "empty_plate"))
    ks = [int(x) for x in arg(a, "--stations", "").split(",")] if "--stations" in a else \
        sorted(int(os.path.basename(d)[1:]) for d in glob.glob(os.path.join(root, "s[0-9]*")) if os.path.exists(os.path.join(d, "to_s0_chain.json")))
    st = [Station(os.path.join(root, f"s{k}"), empty) for k in ks]
    M = np.load(os.path.join(root, "merged.npz"))["P"]; lo = np.percentile(M, 1, 0) - 12; hi = np.percentile(M, 99, 0) + 12
    lo[2] = -3; hi[2] = max(hi[2], 50)
    # snap the grid outward to a 12 mm lattice so it stays the same from cycle to cycle (per-station cache below)
    lo[:2] = np.floor(lo[:2] / 12.0) * 12.0; hi[:2] = np.ceil(hi[:2] / 12.0) * 12.0
    xs, ys, zs = (np.arange(lo[i], hi[i], vs) + vs / 2 for i in range(3))
    X0 = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1).reshape(-1, 3); shape = (len(xs), len(ys), len(zs))
    keep = np.ones(len(X0), bool); os.makedirs(os.path.join(root, "carve"), exist_ok=True); report = {}
    try:
        import torch; GPU = torch.cuda.is_available() and "--cpu" not in a
    except ImportError: GPU = False
    if GPU: import gpu; gpu.check(); X0g = torch.from_numpy(X0.astype(np.float32)).to("cuda")
    from concurrent.futures import ThreadPoolExecutor; POOL = ThreadPoolExecutor(8)
    import hashlib; cache_ok = "--no-cache" not in a; chain = ""
    stride = int(arg(a, "--stride", 2))  # every 2nd 1-mm sweep frame: neighbours differ by ~1 px (half the carve time)
    # a voxel is removed when a station saw it in >= MIN_SEEN frames, >= 25% (and, for small counts, >= 2) of them as
    # background. 8 frames was set for 1-mm sweeps (stride 2: ~16 mm of bed travel). With 10-mm steps that meant 80 mm,
    # which the space beside a tall object's base never gets (2026-11-17 plush: 89% of the hull's base "skirt" was seen
    # as background, but only 26% met the 8-frame rule; >= 3 frames removed 84%). Now ~16 mm of travel, 3..8 frames.
    dzs = [np.median(np.abs(np.diff([f[0] for f in s_.fr]))) for s_ in st if len(s_.fr) > 1]
    dz_eff = float(np.median(dzs)) * stride if dzs else 2.0
    min_seen = int(arg(a, "--min-seen", int(np.clip(round(16.0 / max(dz_eff, 1e-3)), 3, 8))))
    min_dark = 2 if min_seen < 8 else 0
    print(f"carve rule: seen >= {min_seen} frames (sweep step {dz_eff:.1f} mm incl. stride), background >= 25% and >= {min_dark}; "
          f"unsure background (enclosed pockets, middling colour difference) neither carves nor counts as seen", flush=True)
    for k, s in zip(ks, st):
        # cache: a station's removals depend on the grid, its registration, the parameters and the stations before it
        # (each station only evaluates voxels still kept); a new cycle then carves only the new station (was ~8 min
        # for 5 stations, re-carving all of them every cycle)
        chain += json.dumps([k, s.R.round(6).tolist(), s.t.round(4).tolist()])
        key = hashlib.sha1((json.dumps([lo.round(3).tolist(), hi.round(3).tolist(), vs, dil, dthr, len(s.fr), stride, min_seen, "unsure2"] + ([f"dark{DARK_T:g}"] if DARK_T > 0 else [])) + chain).encode()).hexdigest()
        cf = os.path.join(root, "carve", f"rem_s{k}.npz")
        if cache_ok and os.path.exists(cf) and str(np.load(cf)["key"]) == key:
            cz = np.load(cf); idx = cz["idx"]; rem = np.zeros(len(X0), bool); rem[idx] = True
            report[f"s{k}"] = dict(frames=len(s.fr), removes=int((keep & rem).sum()), cached=True); keep &= ~rem
            print(f"s{k}: cached, removes {report[f's{k}']['removes']}, left {keep.sum()}", flush=True); continue
        cache_ok = False  # every later station depends on this one
        sel = np.flatnonzero(keep)  # only voxels still in the hull
        frs = s.fr[::stride]
        if GPU:
            # 2026-11-18 speed-up: projection on the GPU (cv2.projectPoints: ~4 s per frame for 15M voxels, the whole
            # carve took 29 min for 12 stations), silhouettes computed in threads ahead of use; same rule and result
            Xs = X0g[torch.from_numpy(sel).to("cuda")]
            Rk = torch.tensor(s.R, dtype=torch.float32, device="cuda"); tk = torch.tensor(s.t, dtype=torch.float32, device="cuda")
            Xk = gpu.mm(Xs - tk, Rk); del Xs; below = (Xk[:, 2] < -1.0).cpu().numpy()
            cf_ = torch.tensor(s.coef, dtype=torch.float32, device="cuda")
            Vb = torch.stack([Xk[:, 0], Xk[:, 1], Xk[:, 2] + Xk[:, 0] * cf_[0] + Xk[:, 1] * cf_[1] + cf_[2]], -1); del Xk
            mv = torch.tensor(s.mv, dtype=torch.float32, device="cuda")
            dark = torch.zeros(len(sel), dtype=torch.int16, device="cuda"); seen = torch.zeros_like(dark); dds = torch.zeros_like(dark)
            def _sil(fr_):
                z, fimg, femp = fr_; img = cv2.imread(fimg); emp = cv2.imread(femp); M_, U_ = s.silhouette_u(img, emp, dthr, dil)
                return z, img, M_ > 0, U_ == 1, U_ == 2, s.plate_mask(z) > 0
            for j, (z, img, Mv, Pv, Dv, pm) in enumerate(POOL.map(_sil, frs)):
                Mg = torch.from_numpy(Mv).to("cuda"); Pg = torch.from_numpy(Pv).to("cuda"); Pm = torch.from_numpy(pm).to("cuda"); Dg = torch.from_numpy(Dv).to("cuda")
                u, dep = cam.project_torch(par, Vb - float(z) * mv); ui = torch.round(u).long()
                inimg = (dep > 0) & (ui[:, 0] >= 0) & (ui[:, 0] < cam.W) & (ui[:, 1] >= 0) & (ui[:, 1] < cam.H)
                ui = ui.clamp_min(0); ui[:, 0].clamp_(max=cam.W - 1); ui[:, 1].clamp_(max=cam.H - 1)
                inb = inimg & Pm[ui[:, 1], ui[:, 0]] & ~Pg[ui[:, 1], ui[:, 0]]   # unsure pixels: not seen
                isd = inb & Dg[ui[:, 1], ui[:, 0]]; inb = inb & ~isd               # dark-on-dark: counted apart
                val = Mg[ui[:, 1], ui[:, 0]] & inb
                seen += inb; dark += inb & ~val; dds += isd
                if j == len(frs) // 2:  # save one mask overlay per station for checking (unsure background in red, dark-on-dark magenta)
                    ov = img.copy(); ov[Mv] = (0.5 * ov[Mv] + [0, 110, 0]).astype(np.uint8); ov[Pv] = (0, 0, 255); ov[Dv] = (0.5 * ov[Dv] + [110, 0, 110]).astype(np.uint8)
                    cv2.imwrite(os.path.join(root, "carve", f"mask_s{k}.jpg"), cv2.resize(ov, None, fx=0.5, fy=0.5))
            seen, dark, dds = seen.cpu().numpy(), dark.cpu().numpy(), dds.cpu().numpy(); del Vb
        else:
            Xs = X0[sel]; Xk = s.from_s0(Xs); below = Xk[:, 2] < -1.0
            Vb = s.to_b(Xk); dark = np.zeros(len(Xs), np.int16); seen = np.zeros(len(Xs), np.int16); dds = np.zeros(len(Xs), np.int16)
            for j, (z, fimg, femp) in enumerate(frs):
                img = cv2.imread(fimg); emp = cv2.imread(femp); Ms, Us = s.silhouette_u(img, emp, dthr, dil); Ps, Ds = Us == 1, Us == 2; pm = s.plate_mask(z)
                u, dep = cam.project(par, Vb - z * s.mv); ui = np.round(u).astype(int)
                inb = (dep > 0) & (ui[:, 0] >= 0) & (ui[:, 0] < cam.W) & (ui[:, 1] >= 0) & (ui[:, 1] < cam.H)
                inb[inb] &= (pm[ui[inb, 1], ui[inb, 0]] > 0) & ~Ps[ui[inb, 1], ui[inb, 0]]   # unsure pixels: not seen
                isd = np.zeros(len(Xs), bool); isd[inb] = Ds[ui[inb, 1], ui[inb, 0]]; inb &= ~isd   # dark-on-dark: counted apart
                val = np.zeros(len(Xs), bool); val[inb] = Ms[ui[inb, 1], ui[inb, 0]] > 0
                seen += inb; dark += inb & ~val; dds += isd
                if j == len(frs) // 2:  # save one mask overlay per station for checking (unsure background in red)
                    ov = img.copy(); ov[Ms > 0] = (0.5 * ov[Ms > 0] + [0, 110, 0]).astype(np.uint8); ov[Ps] = (0, 0, 255); cv2.imwrite(os.path.join(root, "carve", f"mask_s{k}.jpg"), cv2.resize(ov, None, fx=0.5, fy=0.5))
        rs = below | ((seen >= min_seen) & (dark >= np.maximum(0.25 * np.maximum(seen, 1), min_dark)))
        # dark-on-dark background votes carve only where this station's confident pixels saw (almost) no object: free
        # space in front of the black chassis still goes, a black wing tip seen as object against the disc or a light
        # panel at other bed heights stays
        tot = seen + dds
        rs |= ((seen - dark) < 2) & (tot >= min_seen) & ((dark + dds) >= np.maximum(0.25 * np.maximum(tot, 1), min_dark))
        rem = np.zeros(len(X0), bool); rem[sel[rs]] = True
        np.savez_compressed(cf, idx=sel[rs].astype(np.int32), key=key)
        report[f"s{k}"] = dict(frames=len(s.fr), removes=int((keep & rem).sum())); keep &= ~rem
        print(f"s{k}: {len(s.fr)} frames, removes {report[f's{k}']['removes']}, left {keep.sum()}", flush=True)
    # protect scanned surface: voxels within ~1 voxel of a merged scan point are never carved. A station whose
    # registration is a little off carves away real parts (s5 of the clown: scanned points inside the hull 94% -> 88%,
    # station 4's 86% -> 74%), and the handler plans clearances on this hull. Each station's share of the protected
    # voxels it would have removed is reported as a registration check.
    from scipy.ndimage import binary_dilation
    q = np.floor((M - (np.array([xs[0], ys[0], zs[0]]) - vs / 2)) / vs).astype(int); okq = (q >= 0).all(1) & (q < np.array(shape)).all(1)
    prot = np.zeros(shape, bool); prot[tuple(q[okq].T)] = True; prot = binary_dilation(prot, iterations=2).ravel()
    for k in ks:
        cf = os.path.join(root, "carve", f"rem_s{k}.npz")
        if os.path.exists(cf):
            ri = np.load(cf)["idx"]; hit = int(prot[ri].sum()); report[f"s{k}"]["protected_hits"] = hit
            print(f"s{k}: would have removed {hit} voxels next to scanned points ({hit / max(prot.sum(), 1):.1%} of them)", flush=True)
    keep |= prot
    occ = keep.reshape(shape)
    lab, n = label(occ); sz = np.bincount(lab.ravel()); sz[0] = 0; occ = lab == np.argmax(sz)  # largest blob = the object
    lf = os.path.join(root, "carve", "hull_likely.npz")
    yw = [np.degrees(np.arctan2(s_.R[1, 0], s_.R[0, 0])) for s_ in st]
    one_view = max(abs((y - yw[0] + 180) % 360 - 180) for y in yw) <= 25.0  # e.g. a station rescanned without a turn
    pf = os.path.join(root, "carve", "prior.npz")
    if os.path.exists(pf) and "--no-prior" not in a:
        # known shape (prior_hull.py: a mesh of this object fitted into s0): planning hull = this hull within the
        # filled mesh grown by 'grow' mm (s0 frame, so it holds for every station). Scan points stay in the planning
        # model anyway (objpose.Model adds them)
        from scipy.ndimage import distance_transform_edt, binary_fill_holes, binary_dilation
        from scipy.spatial import cKDTree
        pr = np.load(pf); Vp = pr["V"].astype(float); g = float(pr["grow"])
        lo3 = Vp.min(0) - g - 2; hi3 = Vp.max(0) + g + 2
        ix = [np.nonzero((c >= lo3[i]) & (c <= hi3[i]))[0] for i, c in enumerate((xs, ys, zs))]
        Cx, Cy, Cz = np.meshgrid(xs[ix[0]], ys[ix[1]], zs[ix[2]], indexing="ij")
        dd, _ = cKDTree(Vp).query(np.c_[Cx.ravel(), Cy.ravel(), Cz.ravel()], distance_upper_bound=g + vs)
        shell = (dd <= vs).reshape(Cx.shape); inside = binary_fill_holes(binary_dilation(shell, iterations=1))
        near = (dd <= g).reshape(Cx.shape)
        sub = inside | near
        sub |= (Cz < 1.5) & binary_dilation(sub, iterations=3)  # down to the plate under it
        sub = distance_transform_edt(~sub) * vs <= g if g > 0 else sub
        prior = np.zeros(shape, bool); prior[np.ix_(*ix)] = sub
        oP = occ & prior
        np.savez_compressed(lf, occ=oP, origin=[xs[0] - vs / 2, ys[0] - vs / 2, zs[0] - vs / 2], voxel=vs)
        report["planning_voxels"] = int(oP.sum())
        print(f"planning hull (known-shape prior, fit median {float(pr['median']):.2f} mm, grown {g:.0f} mm): {int(oP.sum())} of {int(occ.sum())} voxels", flush=True)
    elif one_view and "--no-depth" not in a:
        # single view: the planning hull = this hull within 8 mm of the depth-carved one. The depth carve alone loses
        # real surface by up to 5.8 mm (clown_auto s0/s2/s4 alone vs the NeuS mesh); 8 mm around it keeps all of it
        # and drops the smear toward the camera (~60 mm deep). objpose.Model plans on this file when it exists.
        from scipy.ndimage import distance_transform_edt
        I = np.argwhere(occ); Xo = (I + 0.5) * vs + (np.array([xs[0], ys[0], zs[0]]) - vs / 2); s = st[0]
        fr_ = depth_free(s, s.to_b(s.from_s0(Xo))); oL = occ.copy(); oL[tuple(I[fr_].T)] = False
        lab, n = label(oL); sz = np.bincount(lab.ravel()); sz[0] = 0; oL = lab == np.argmax(sz)
        # grown from the parts >= 4 mm above the plate only: a thin layer (z < 3.3 mm) of the smear survives the depth
        # carve (a voxel 1 mm up is only ~3 mm in depth in front of the plate point behind it); grown, it brought the
        # phantom back up to 11 mm (clown_fast3). The real object's base lies within 4 mm under its real parts.
        # + an opening: ~260 stray voxels at 4-9 mm in the smear regrew a 70k-voxel phantom (clown_fast3)
        from scipy.ndimage import binary_opening
        oG = binary_opening(oL & (zs >= 4.0)[None, None, :], iterations=2)
        oP = occ & (distance_transform_edt(~oG) * vs <= 8.0)
        np.savez_compressed(lf, occ=oP, origin=[xs[0] - vs / 2, ys[0] - vs / 2, zs[0] - vs / 2], voxel=vs)
        report["planning_voxels"] = int(oP.sum())
        print(f"planning hull (single view, depth-trimmed): {int(oP.sum())} of {int(occ.sum())} voxels (depth carve alone {int(oL.sum())})", flush=True)
    elif os.path.exists(lf): os.remove(lf)  # several views: their silhouettes cut the single-view smear
    from skimage.measure import marching_cubes
    import trimesh
    vert, faces, nrm, _ = marching_cubes(np.pad(occ.astype(np.float32), 1), 0.5)
    vert = (vert - 1) * vs + [xs[0] - vs / 2, ys[0] - vs / 2, zs[0] - vs / 2]
    mesh = trimesh.Trimesh(vert, faces[:, ::-1], process=True); trimesh.smoothing.filter_taubin(mesh, iterations=10)
    V, N = mesh.vertices, mesh.vertex_normals
    # colour: best-facing unoccluded station view (mid-sweep frame)
    best = np.full(len(V), -1.0); colr = np.full((len(V), 3), 128, np.uint8)
    for s in st:
        z, fimg, _ = s.fr[len(s.fr) // 2]; img = cv2.imread(fimg)
        Pb = s.to_b(s.from_s0(V)) - z * s.mv; u, dep = cam.project(par, Pb); ui = np.round(u).astype(int)
        C = np.array(par["pos"]); vdir = C - Pb; vdir /= np.linalg.norm(vdir, axis=1, keepdims=True)
        cosv = np.einsum("ij,ij->i", N @ s.R, vdir)  # normal into station frame (rotation only; bed frame ~ station frame)
        ok = (dep > 0) & (ui[:, 0] >= 0) & (ui[:, 0] < cam.W) & (ui[:, 1] >= 0) & (ui[:, 1] < cam.H)
        zb = np.full((cam.H // 2, cam.W // 2), np.inf); q = ui[ok] // 2
        np.minimum.at(zb, (q[:, 1], q[:, 0]), dep[ok])
        vis = np.zeros(len(V), bool); vis[ok] = dep[ok] <= zb[q[:, 1], q[:, 0]] + 2.0
        better = vis & (cosv > best); best[better] = cosv[better]; colr[better] = img[ui[better, 1], ui[better, 0]][:, ::-1]
    mesh.visual.vertex_colors = np.c_[colr, np.full(len(colr), 255)]
    mesh.export(os.path.join(root, "carve", "hull.ply"))
    np.savez_compressed(os.path.join(root, "carve", "hull_voxels.npz"), occ=occ, origin=[xs[0] - vs / 2, ys[0] - vs / 2, zs[0] - vs / 2], voxel=vs)
    report.update(stations=ks, voxels=int(occ.sum()), extent_mm=np.ptp(V, 0).round(1).tolist(), faces=int(len(mesh.faces)),
                  coloured_frac=float(np.mean(best > 0)))
    json.dump(report, open(os.path.join(root, "carve", "report.json"), "w"), indent=1); print(json.dumps(report, indent=1))

if __name__ == "__main__":
    main()
