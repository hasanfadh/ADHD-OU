import numpy as np

FS = 1000
MIN_FIX = 50
GEOM = {"rojas": (1920, 1080, .52, .29, .60)}
drift_indices = ((0, 0), (0, 1), (1, 0), (1, 1))
diffusion_indices = ((0, 0), (0, 1), (1, 1))


def angles(xy, dataset):
    rx, ry, w, h, d = GEOM[dataset]
    return np.degrees(np.arctan((xy / [rx, ry] - .5) * [w, h] / d))


def ou(seg):
    z = seg - seg.mean(0)
    x, y = z[:-1], z[1:]
    n = len(x)

    try:
        inv = np.linalg.inv(x.T @ x)
    except np.linalg.LinAlgError:
        return None
    A = (inv @ x.T @ y).T
    B = (np.eye(2) - A) * FS

    e = y - x @ A.T
    sr = e.T @ e / max(n - 2, 1)
    S = sr * FS

    sb = np.sqrt(np.abs(
        np.diag(sr)[:, None] * np.diag(inv)[None, :]
    )) * FS

    ss = np.sqrt(
        (np.diag(S)[:, None] * np.diag(S)[None, :]
         + S ** 2) / n
    )

    v = np.array(
        [m[i, j] for m in (B, sb)
         for i, j in drift_indices]
        +
        [m[i, j] for m in (S, ss)
         for i, j in diffusion_indices]
    )

    return v if np.isfinite(v).all() else None


def runs(xy, t=None, step=None):
    valid = np.isfinite(xy).all(1)
    if t is not None:
        valid &= np.isfinite(t)
    idx = np.flatnonzero(valid)
    br = np.diff(idx) != 1
    if t is not None:
        br |= ~np.isclose(np.diff(t[idx]), step, rtol=1e-5, atol=1e-8)
    for r in np.split(idx, np.flatnonzero(br) + 1):
        if len(r):
            yield xy[r]
