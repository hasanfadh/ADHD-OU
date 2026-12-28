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
    # OU process sampled at discrete steps -> VAR(1) on mean-centred gaze (Fasen 2013 Eq.5)
    z = seg - seg.mean(0)
    x, y = z[:-1], z[1:]
    n = len(x)

    # OLS estimate of the VAR(1) coefficient matrix A (Fasen 2013 Eq.6; OLS Rajh-Weber et al. 2025 Eq.3-4)
    try:
        inv = np.linalg.inv(x.T @ x)
    except np.linalg.LinAlgError:
        return None
    A = (inv @ x.T @ y).T
    # drift matrix via Euler-Maruyama, B = (I - A)/dt (Sarkka & Solin 2019 Alg.8.1; exact form Eq.6.24)
    B = (np.eye(2) - A) * FS

    # residuals and diffusion covariance S = Sigma_res/dt ~ Gamma Gamma^T (Sarkka & Solin 2019 Eq.6.25)
    e = y - x @ A.T
    sr = e.T @ e / max(n - 2, 1)
    S = sr * FS

    # standard errors of A entries, scaled by 1/dt for the drift (Durdan et al. 2021 Eq.14; Gelman 2023)
    sb = np.sqrt(np.abs(
        np.diag(sr)[:, None] * np.diag(inv)[None, :]
    )) * FS

    # standard errors of covariance entries under Gaussian data (Ranazzi et al. 2026 App.A Eq.A3/A15)
    ss = np.sqrt(
        (np.diag(S)[:, None] * np.diag(S)[None, :]
         + S ** 2) / n
    )

    # 14 OU features: drift B (4) + SE (4), diffusion S (3) + SE (3)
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
