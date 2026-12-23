"""Fixed 500 ms end-aligned windows, matching the experimental timing audit."""
import numpy as np

WINDOW_MS = 500
ARRAY_MS = 750


def trial_windows(t, event):
    ix = np.flatnonzero(np.isin(event, range(1, 9)))
    if len(ix):
        ix = ix[np.r_[True, (np.diff(ix) != 1) | (event[ix[1:]] != event[ix[:-1]])]]
    pending = []
    rows = []
    trial = 0
    for k in ix:
        code = int(event[k])
        if code == 8:
            continue
        pending.append(k)
        if code != 7:
            continue
        trial += 1
        codes = [int(event[j]) for j in pending]
        ok = len(codes) == 5 and all(c in (1, 2) for c in codes[:3]) and codes[3] in (3, 4, 5, 6)
        if not ok or not np.all(np.isfinite(t[pending])) or not np.all(np.diff(t[pending]) > 0):
            rows.append(dict(trial=trial, delay=0, status='invalid_trial',
                             event_codes=' '.join(map(str, codes))))
        else:
            for pos, (i, j) in enumerate(zip(pending[:3], pending[1:4]), 1):
                interval = float(t[j] - t[i])
                end = float(t[j])
                start = end - WINDOW_MS
                rows.append(dict(
                    trial=trial, delay=pos, load_code=codes[0], same_load=len(set(codes[:3])) == 1,
                    array_row=int(i), next_row=int(j), array_ms=float(t[i]), next_ms=end,
                    interval_ms=interval, start_ms=start, end_ms=end,
                    status='accepted' if interval >= ARRAY_MS + WINDOW_MS else 'short_interval'))
        pending = []
    if pending:
        rows.append(dict(trial=trial + 1, delay=0, status='trailing_without_probe',
                         event_codes=' '.join(str(int(event[j])) for j in pending)))
    return rows


def delay_windows(t, event):
    rows = trial_windows(t, event)
    windows = [(r['array_row'], r['next_row'], r['start_ms'], r['end_ms'])
               for r in rows if r['status'] == 'accepted']
    rejected = sum(1 if r['delay'] else 3 for r in rows if r['status'] != 'accepted')
    return windows, rejected


def availability(t, xy, rows):
    """Count samples separately from timing; no gaze-based exclusions here."""
    for r in rows:
        if r['status'] != 'accepted':
            continue
        i, j = r['array_row'], r['next_row']
        tt = t[i:j]
        xx = xy[i:j]
        mask = np.isfinite(tt) & (tt >= r['start_ms']) & (tt < r['end_ms'])
        tt = tt[mask]
        xx = xx[mask]
        valid = np.isfinite(xx).all(axis=1)
        good_t = tt[valid]
        # A complete grid is exactly 500 samples at 1 ms, beginning at start.
        grid = len(tt) == WINDOW_MS and np.allclose(tt - r['start_ms'], np.arange(WINDOW_MS), rtol=0, atol=1e-6)
        r.update(observed_samples=len(tt), valid_samples=int(valid.sum()),
                 valid_fraction=float(valid.sum() / WINDOW_MS), complete_grid=bool(grid),
                 complete_valid=bool(grid and valid.all()))
    return rows
