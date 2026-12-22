"""AMD (ROCm) support for the GPU steps. ROCm PyTorch uses the same torch.cuda API as NVIDIA, so the scripts run as they
are, except for one thing: with torch 2.14.0+rocm7.2 on an RX 9070 XT (gfx1201), large matrix products are SILENTLY
WRONG: (n, k) @ (k, m) in every row past 2^19, batches of 3x3 products past 2^16. Training (917,504 points per step),
the carve and the pixel labels all go past that. mm() and rows() cut such products into safe parts on AMD; on NVIDIA
they are the plain operation. check() compares the GPU with the CPU at the sizes the app uses, so a card or driver with
another fault stops the build with a message instead of making a bad model.
usage: python tools/gpu.py   (runs the check)"""
import os, shutil, importlib.util
import torch

ROCM = getattr(torch.version, "hip", None) is not None
MAX_ROWS, MAX_BATCH = 1 << 18, 1 << 15   # well below the limits found (2^19 rows, 2^16 matrices)

def mm(a, b):
    """a @ b for a (n, k) with a small matrix b, or a batch a (n, i, k) with b (k,), (k, j) or a batch (n, k, j)."""
    lim = MAX_ROWS if a.dim() == 2 else MAX_BATCH
    if not ROCM or len(a) <= lim: return a @ b
    if a.dim() == 3 and b.dim() == 3 and len(b) == len(a): return torch.cat([x @ y for x, y in zip(a.split(lim), b.split(lim))])
    return torch.cat([x @ b for x in a.split(lim)])

def rows(fn, x):
    """fn(x) for a network that treats every row of x on its own."""
    return fn(x) if not ROCM or len(x) <= MAX_ROWS else torch.cat([fn(c) for c in x.split(MAX_ROWS)])

def can_compile():
    """torch.compile usable? Needs triton, and on AMD triton builds a small helper with the system's C compiler.
    Without: eager PyTorch, same result, slower."""
    if importlib.util.find_spec("triton") is None: return False
    return not ROCM or bool(os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang"))

def check():
    """AMD only: raises RuntimeError when the card's matrix products differ from the CPU's."""
    if not ROCM: return
    g = torch.Generator().manual_seed(0); r = lambda *s: torch.randn(*s, generator=g)
    net = torch.nn.Linear(35, 64); w = r(917504, 64)
    def train_step(dev):
        n = torch.nn.Linear(35, 64).to(dev); n.load_state_dict(net.state_dict()); y = rows(n, x.to(dev)); (y * w.to(dev)).mean().backward()
        return y.detach().cpu(), n.weight.grad.cpu()
    x = r(917504, 35); P, R3 = r(2_000_000, 3), r(3, 3); A, B, v = r(300_000, 3, 3), r(300_000, 3, 3), r(300_000, 3, 1)
    (y0, g0), (y1, g1) = train_step("cpu"), train_step("cuda")
    tests = [("network", y0, y1), ("gradient", g0, g1)]
    tests += [(nm, a @ b, mm(a.cuda(), b.cuda()).cpu()) for nm, a, b in (("points", P, R3), ("rotations", A, B), ("rays", A, v))]
    bad = [nm for nm, c, d in tests if not bool((c - d).abs().max() <= 1e-3 * c.abs().max())]   # NaN counts as bad
    if bad: raise RuntimeError(f"this AMD card / driver computes wrong results ({', '.join(bad)}), so the model would be wrong. "
                               "Export the scan and build it on another PC.")

if __name__ == "__main__":
    if not torch.cuda.is_available(): raise SystemExit("no usable graphics card")
    check(); print(f"{torch.cuda.get_device_name(0)}: " + ("matrix check ok" if ROCM else "NVIDIA, no check needed") + f", torch.compile {'on' if can_compile() else 'off (slower)'}")
