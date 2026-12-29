"""The arrays that every implementation writes for a step, their limits, and the comparison. verify.py uses them."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import CONFIGS, header, split  # noqa: E402

FORWARD = ("encoded ln1 ln1_mean ln1_rstd qkv preatt att atty attproj residual2 ln2 ln2_mean ln2_rstd fch fch_gelu "
           "fcproj residual3 lnf lnf_mean lnf_rstd logits probs losses mean_loss").split()
BACKWARD = "dlogits dlnf dresidual3 dresidual2 dfch dpreatt dqkv dencoded".split()
LIMITS = dict(forward=(3e-5, 3e-4), gradient=(3e-6, 2e-3), m=(3e-7, 2e-3), v=(3e-10, 2e-3), theta=(1e-6, 2e-6),
              decay=(1e-7, 2e-7))  # Not in the protocol, for the check of the decay alone.


def shape(name, c):
    B, T, C, H, L = (c[k] for k in "BTCHL")
    name = name[1:] if name in BACKWARD else name
    if name in ("preatt", "att"):
        return L, B, H, T, T
    if name == "mean_loss":
        return (1,)
    if name in ("logits", "probs"):
        return B, T, c["V"]
    if name == "losses":
        return B, T
    lead = () if name in ("encoded",) or name.startswith("lnf") else (L,)
    width = {"qkv": 3*C, "fch": 4*C, "fch_gelu": 4*C}.get(name, C)
    return (*lead, B, T) if name.endswith(("_mean", "_rstd")) else (*lead, B, T, width)


def read(path, dims=None):
    a = np.fromfile(path, "<f4")
    return a if dims is None else a.reshape(dims)


def state(path, c):
    a = read(path)
    P = header(c, 0)[9]
    assert a[:10].tolist() == header(c, 0)[:10] and a[10] == a[11] and a.size == 12+3*P, path
    return a[10], [split(a[12+i*P:12+(i+1)*P], c) for i in range(3)]


def compare(name, ref, actual, limit, rows):
    """Return the largest error in units of the limit."""
    atol, rtol = LIMITS[limit]
    ref, actual = ref.astype("f8"), actual.astype("f8")
    if ref.shape != actual.shape or not np.isfinite(actual).all():
        rows.append((name, np.inf, np.inf, ref.size, (), np.nan, np.nan))
        return np.inf
    error = abs(actual-ref)
    scaled = error/(atol+rtol*abs(ref))
    at = np.unravel_index(scaled.argmax(), scaled.shape)
    over = np.argwhere(scaled > 1)
    first = tuple(int(i) for i in (over[0] if len(over) else at))
    rows.append((name, error.max(), scaled.max(), len(over), first, ref[first], actual[first]))
    return scaled.max()


def table(rows):
    return "\n".join([
        f"{'array':20}{'max error':>11}{'of limit':>10}{'over':>7}  first over, or worst: index, reference, actual",
        *(f"{name:20}{error:11.2e}{scaled:10.3f}{over:7}  {','.join(map(str, at))}  {a:.7g}  {b:.7g}"
          for name, error, scaled, over, at, a, b in rows)])


def own(c, before, folder):
    """The update that the formula gives for these gradients, in double precision."""
    u, (theta, m, v) = state(before, c)
    grads = split(read(folder/"grads.f32"), c)
    u = int(u)+1
    expected = [{}, {}, {}]
    for name, g in grads.items():
        g = g.astype("f8")
        mm = .9*m[name]+.1*g
        vv = .999*v[name]+.001*g*g
        expected[0][name] = theta[name]-.001*(mm/(1-.9**u)/(np.sqrt(vv/(1-.999**u))+1e-8)+.01*theta[name])
        expected[1][name], expected[2][name] = mm, vv
    return expected

