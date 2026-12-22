"""Camera model for the U1 chamber camera.

World frame ("chassis"): X, Y = printer gcode coordinates (mm); z = height above the NOZZLE plane
(a point at height h on a bed that is at gcode Z has z = h - Z). The camera is fixed to the frame.
Params dict: pos (3), ypr (yaw, pitch, roll in deg), f (px), c (cx, cy), dist (k1, k2, p1, p2, k3).
"""
import json, os
import numpy as np, cv2

W, H = 1920, 1080

def rot(ypr):
    y, p, r = np.radians(ypr)
    # camera looks along +Y_world at yaw=0, pitch=0; yaw about world z (left positive), pitch down positive
    fwd = np.array([-np.sin(y) * np.cos(p), np.cos(y) * np.cos(p), -np.sin(p)])
    right0 = np.array([np.cos(y), np.sin(y), 0.0])
    up0 = np.cross(right0, fwd)
    right = np.cos(np.radians(r)) * right0 + np.sin(np.radians(r)) * up0
    down = -np.cross(right, fwd)  # image y axis points down
    down = np.cross(fwd, right)
    return np.stack([right, down, fwd])  # rows: camera x, y, z axes in world coords

def K(par):
    return np.array([[par["f"], 0, par["c"][0]], [0, par["f"], par["c"][1]], [0, 0, 1.0]])

OFF = -1.0e6   # projection of a point the model cannot map (behind the camera / beyond the valid field)
_RV = {}
def r_valid(par):
    """largest normalised radius where the radial polynomial still increases (x 0.96 margin). Beyond it the model
    FOLDS BACK: a point far outside the view lands inside the image at a wrong pixel (2026-11-18: toolhead-box corners
    at r 1.27/1.50 drew into the image; f 1310 / k1 -0.397 model: limit 1.196 = 1023 px from the centre)."""
    k1, k2, _, _, k3 = (list(par["dist"]) + [0.0] * 5)[:5]
    key = (k1, k2, k3)
    if key not in _RV:
        r = np.linspace(0, 4, 40001); rd = r * (1 + k1 * r ** 2 + k2 * r ** 4 + k3 * r ** 6); d = np.diff(rd) <= 0
        _RV[key] = 0.96 * (r[np.argmax(d)] if d.any() else 4.0)
    return _RV[key]

def project(par, P, clip=True):
    """clip (default): points behind the camera or beyond r_valid get uv = OFF (outside every image bounds check)"""
    R = rot(par["ypr"]); t = -R @ np.asarray(par["pos"], float)
    rv, _ = cv2.Rodrigues(R)
    uv, _ = cv2.projectPoints(np.asarray(P, np.float64).reshape(-1, 1, 3), rv, t, K(par), np.asarray(par["dist"], float))
    pc = (np.asarray(P, float).reshape(-1, 3) - np.asarray(par["pos"], float)) @ R.T; depth = pc[:, 2]
    uv = uv.reshape(-1, 2)
    if clip:
        with np.errstate(divide="ignore", invalid="ignore"):
            bad = (depth <= 1e-6) | (np.hypot(pc[:, 0], pc[:, 1]) > r_valid(par) * np.maximum(depth, 1e-9))
        if bad.any(): uv = uv.copy(); uv[bad] = OFF
    return uv, depth

def to_vec(par, keys):
    v = []
    for k in keys:
        v += list(np.atleast_1d(par[k]).astype(float))
    return np.array(v)

def from_vec(v, keys, base):
    par = {k: (list(x) if isinstance(x, (list, tuple, np.ndarray)) else x) for k, x in base.items()}
    i = 0
    for k in keys:
        n = len(np.atleast_1d(base[k]))
        par[k] = list(v[i:i + n]) if n > 1 else float(v[i]); i += n
    return par

def save(par, path):
    json.dump({k: (list(map(float, v)) if isinstance(v, (list, tuple, np.ndarray)) else float(v)) for k, v in par.items()}, open(path, "w"), indent=1)

def load(path):
    return json.load(open(path))

def project_torch(par, P, clip=True):
    """project() on the GPU (2026-11-18, carve speed-up: 15M voxels took 4.1 s per frame with cv2.projectPoints).
    P: (N, 3) float32 torch tensor on any device. Same OpenCV model (k1, k2, p1, p2, k3) and the same clipping
    (uv = OFF behind the camera or beyond r_valid). Returns (uv (N, 2), depth (N,)) as torch tensors."""
    import torch; from gpu import mm
    R = torch.tensor(rot(par["ypr"]), dtype=torch.float32, device=P.device); C = torch.tensor(np.asarray(par["pos"], float), dtype=torch.float32, device=P.device)
    pc = mm(P - C, R.T); z = pc[:, 2]; zs = torch.where(z.abs() > 1e-9, z, torch.full_like(z, 1e-9))
    x, y = pc[:, 0] / zs, pc[:, 1] / zs; k1, k2, p1, p2, k3 = (list(par["dist"]) + [0.0] * 5)[:5]
    r2 = x * x + y * y; rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x); yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    uv = torch.stack([par["f"] * xd + par["c"][0], par["f"] * yd + par["c"][1]], -1)
    if clip:
        bad = (z <= 1e-6) | (r2.sqrt() > r_valid(par)); uv = torch.where(bad[:, None], torch.full_like(uv, OFF), uv)
    return uv, z
