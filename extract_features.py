#!/usr/bin/env python3
"""Fixation-level Sharma-inspired pupil extraction, matched to SIVP gaze segments.
Uses frozen extraction references, gaze/ modules, and raw session CSVs.
C3 and nine feature formulas are unchanged from the validated primary run.
No classification or changes to existing gaze predictors.
"""
import contextlib
import io
import sys
import hashlib
from pathlib import Path
import argparse
import json
import zipfile
import numpy as np
import pandas as pd

GROUP_MAP = {'off-ADHD': 'off', 'Ctrl': 'ctrl'}
MAD_N = 16.0
MAX_SPEED_DT = 200.0
MIN_GAP, MAX_GAP, PAD = 75.0, 2000.0, 50.0
WINDOW_MS = 500
MIN_COVERAGE_NUM = 4
MIN_COVERAGE_DEN = 5
KEYS = ['sub', 'grp']
WINDOW_KEYS = KEYS + ['trial', 'delay']
PUPIL_FEATURES = ['pupil_max_size', 'pupil_mean_size', 'pupil_median_size',
    'pupil_max_constriction_rate', 'pupil_mean_constriction_rate', 'pupil_median_constriction_rate',
    'pupil_max_dilation_rate', 'pupil_mean_dilation_rate', 'pupil_median_dilation_rate']
TRAD_FEATURES = ['FC_rate', 'OL_ratio', 'Radius_50', 'Dist_CM', 'FC_rate_10', 'OL_ratio_10',
    'FC_rate_25', 'OL_ratio_25', 'FC_rate_50', 'OL_ratio_50']
OU_FEATURES = ['B00', 'B01', 'B10', 'B11', 'sB00', 'sB01', 'sB10', 'sB11',
    'S00', 'S01', 'S11', 'sS00', 'sS01', 'sS11']


def read_ou(source, name):
    if source.is_file():
        with zipfile.ZipFile(source) as z:
            matches = [n for n in z.namelist() if Path(n).name == name]
            if len(matches) != 1:
                raise ValueError(f'Expected exactly one {name} in {source}: {matches}')

            with z.open(matches[0]) as f:
                return pd.read_csv(f)

    matches = list(source.rglob(name))
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one {name} in {source}: {matches}')

    return pd.read_csv(matches[0])


def speed_mask(t, p, valid):
    """Max absolute adjacent-valid slope; slopes across dt>200 ms excluded.
    Unscaled MAD. A sample without either eligible neighbor is not retained,
    consistent with the source comparison speed <= threshold. Count separately.
    """
    ix = np.flatnonzero(valid)
    tv, pv = t[ix], p[ix]
    dt = np.diff(tv)
    slopes = np.abs(np.diff(pv) / dt)
    slopes[dt > MAX_SPEED_DT] = np.nan

    # fmax ignores one NaN; both NaN => NaN.
    speeds = np.fmax(np.r_[np.nan, slopes], np.r_[slopes, np.nan]) if ix.size else np.empty(0)
    finite = np.isfinite(speeds)
    if not finite.any():
        raise ValueError('No eligible pupil speed in recording; cannot estimate MAD.')

    med = float(np.median(speeds[finite]))
    mad = float(np.median(np.abs(speeds[finite] - med)))
    threshold = med + MAD_N * mad
    keep = finite & (speeds <= threshold)
    out = np.zeros(len(t), dtype=bool)
    out[ix[keep]] = True
    high = np.zeros(len(t), dtype=bool)
    high[ix[finite & ~keep]] = True
    undefined = np.zeros(len(t), dtype=bool)
    undefined[ix[~finite]] = True
    return out, high, undefined, dict(speed_median=med, speed_mad=mad,
        speed_threshold=threshold, speed_mad_zero=mad == 0,
        session_speed_evaluable=int(finite.sum()), session_speed_outliers=int(high.sum()),
        session_speed_undefined=int(undefined.sum()))


def gap_mask(t, valid):
    """One pass over adjacent valid timestamps (not missing row counts).
    Strict bounds: 75 < gap < 2000; remove t > left-50 and t < right+50.
    No expansion across unbounded leading/trailing gaps; no recursive padding.
    Uses interval unions rather than MATLAB's large pairwise matrix.
    """
    ix = np.flatnonzero(valid)
    tv = t[ix]
    dt = np.diff(tv)
    g = np.flatnonzero((dt > MIN_GAP) & (dt < MAX_GAP))
    left, right = tv[g], tv[g+1]
    lo = np.searchsorted(tv, left - PAD, side='right')
    hi = np.searchsorted(tv, right + PAD, side='left')
    edges = np.zeros(len(tv)+1, dtype=np.int64)
    np.add.at(edges, lo, 1)
    np.add.at(edges, hi, -1)
    remove = np.cumsum(edges[:-1]) > 0
    out = valid.copy()
    out[ix[remove]] = False
    return out, left, right, dt


def compute_features(p, valid):
    """p and valid are on the original 1-ms window grid; no bridging gaps."""
    p = np.asarray(p, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    values = p[valid]
    pair = valid[:-1] & valid[1:]
    rates = np.diff(p)[pair]  # recorded units/ms, dt = 1 ms
    if not len(values) or not len(rates):
        raise ValueError('Cannot compute all nine features without samples and pairs.')

    contraction = -rates[rates < 0]
    dilation = rates[rates > 0]
    def directional(x):
        if not len(x):
            return (0., 0., 0.)  # observed absence, not missing-value imputation

        return float(x.max()), float(x.sum()/len(rates)), float(np.median(x))

    vals = (float(values.max()), float(values.mean()), float(np.median(values)),
            *directional(contraction), *directional(dilation))
    return dict(zip(PUPIL_FEATURES, vals)), len(contraction), len(dilation), int((rates == 0).sum())


def self_test():
    p = np.array([6000, 6004, 6002, 6008, np.nan, 6010, 6008, 6012.])
    f, nc, nd, nz = compute_features(p, np.isfinite(p))
    np.testing.assert_allclose(list(f.values()), [6012, 6006.285714285714, 6008, 2, .8, 2, 6, 2.8, 4])
    assert (nc, nd, nz) == (2, 3, 0)
    f, nc, nd, nz = compute_features([1, 2, 2, 4], [True]*4)
    np.testing.assert_allclose(list(f.values()), [4, 2.25, 2, 0, 0, 0, 2, 1, 1.5])
    assert (nc, nd, nz) == (0, 2, 1)
    f, *_ = compute_features([2, 2, 2], [True]*3)
    assert all(f[x] == 0 for x in PUPIL_FEATURES[3:])
    t = np.arange(1000, dtype=float)
    p = np.full(1000, 1000.)
    p[500] = 2000
    valid = np.ones(1000, bool)
    valid[200:300] = False
    c2, high, undef, info = speed_mask(t, p, valid)
    assert high.sum() == 3 and high[499:502].all() and not undef.any()
    c3, left, right, _ = gap_mask(t, c2)
    assert c3[149] and not c3[150] and not c3[349] and c3[350]
    assert np.all(~c3 | c2)

    # Strict endpoints of the gap-span criterion.
    got, left, right, _ = gap_mask(np.array([0., 75., 2075., 2076.]), np.ones(4, bool))
    assert got.all() and len(left) == 0
    print('Synthetic feature and C3 checks passed.', flush=True)


def min_count(n):
    """Exact ceil(0.8*n), without float rounding."""
    return (MIN_COVERAGE_NUM * n + MIN_COVERAGE_DEN - 1) // MIN_COVERAGE_DEN


def index_runs(xy, t):
    # Same split conditions as original gaze_helpers.runs, retain row indices.
    idx = np.flatnonzero(np.isfinite(xy).all(1) & np.isfinite(t))
    br = (np.diff(idx) != 1) | ~np.isclose(np.diff(t[idx]), 1, rtol=1e-5, atol=1e-8)
    return [r for r in np.split(idx, np.flatnonzero(br)+1) if len(r)]


def fixation_tests():
    self_test()
    assert [min_count(n) for n in [49,50,99,100,199,200,499,500]] == [40,40,80,80,160,160,400,400]
    xy = np.ones((9,2))
    xy[3] = np.nan
    t = np.array([0,1,2,3,4,5,7,8,9.])
    assert [r.tolist() for r in index_runs(xy,t)] == [[0,1,2],[4,5],[6,7,8]]

    # No pair across a missing pupil sample; no rate across fixation boundaries.
    p = np.array([2.,3.,1000.,5.,6.])
    v = np.array([1,1,0,1,1],bool)
    f, nc, nd, nz = compute_features(p,v)
    assert (nc,nd,nz)==(0,2,0) and f['pupil_max_dilation_rate']==1
    print('Fixation coverage and indexed-run checks passed.', flush=True)


def load_sivp(source):
    """Import original modules unmodified, including from ZIP (pure Python)."""
    source = source.resolve()
    if source.is_file():
        with zipfile.ZipFile(source) as z:
            candidates=[n for n in z.namelist() if Path(n).name=='gaze_helpers.py']

        if len(candidates)!=1:
            raise ValueError('SIVP archive must contain exactly one gaze_helpers.py')

        root = str(source)+'/'+str(Path(candidates[0]).parent) if '/' in candidates[0] else str(source)
    else:
        candidates=list(source.rglob('gaze_helpers.py'))
        if len(candidates)!=1:
            raise ValueError('Cannot uniquely locate original gaze_helpers.py')

        root=str(candidates[0].parent)

    sys.path.insert(0,root)
    import gaze_helpers as gh
    import delay_windows as dw
    import config as cfg
    if gh.FS != 1000 or gh.MIN_FIX != 50 or dw.WINDOW_MS != 500:
        raise ValueError('Unexpected original SIVP settings')

    if set(cfg.TRAD)!=set(TRAD_FEATURES) or set(cfg.OU)!=set(OU_FEATURES):
        raise ValueError('Unexpected original SIVP feature definitions')

    return gh,dw,cfg


def read_and_align(path,w,meta,dw):
    """Keep original row positions for SIVP; C3 computed on finite timestamps."""
    d=pd.read_csv(path,usecols=['subject','group','session','time_ms','gaze_x','gaze_y','pupil','event'])
    for col,expected in [('subject',meta.subject),('group',meta.group),('session',meta.session)]:
        if not d[col].eq(expected).all():
            raise ValueError(f'{path}: unexpected {col}')

    t=d.time_ms.to_numpy(float)
    xy=d[['gaze_x','gaze_y']].to_numpy(float)
    p=d.pupil.to_numpy(float)
    event=d.event.to_numpy(float)
    finite=np.isfinite(t)
    tf=t[finite]
    pf=p[finite]
    if not len(tf) or np.any(np.diff(tf)<=0) or np.any(tf!=np.rint(tf)):
        raise ValueError(f'{path}: expected strictly increasing integer-ms timestamps')

    v0=np.isfinite(pf)&(pf>0)
    v2,_,_,speed=speed_mask(tf,pf,v0)
    v3,left,_,_=gap_mask(tf,v2)
    c0=np.zeros(len(t),bool)
    c3=c0.copy()
    c0[finite]=v0
    c3[finite]=v3
    timing=dw.availability(t,xy,dw.trial_windows(t,event))
    accepted=[r for r in timing if r['status']=='accepted']
    actual=pd.DataFrame(accepted)
    cols=['trial','delay','load_code','array_row','next_row','start_ms','end_ms','observed_samples','valid_samples']
    np.testing.assert_array_equal(actual[cols].to_numpy(float),w[cols].to_numpy(float),err_msg=f'{path}: SIVP window mismatch')
    base=dict(sub=int(meta.subject),grp=meta.grp,session=int(meta.session),age=float(meta.age))
    wa=[]
    for r in accepted:
        i,j=r['array_row'],r['next_row']
        tt=t[i:j]
        mask=np.isfinite(tt)&(tt>=r['start_ms'])&(tt<r['end_ms'])
        ids=i+np.flatnonzero(mask)
        valid=c3[ids]
        pairs=valid[:-1]&valid[1:]&(np.diff(t[ids])==1)
        wa.append(dict(**base,trial=r['trial'],delay=r['delay'],start_ms=r['start_ms'],end_ms=r['end_ms'],
                       observed_samples=len(ids),gaze_valid_samples=r['valid_samples'],C0_retained=int(c0[ids].sum()),
                       C3_retained=int(valid.sum()),C3_adjacent_pairs=int(pairs.sum())))

    return t,xy,p,c3,accepted,pd.DataFrame(wa),dict(**speed,session_C0_retained=int(c0.sum()),session_C3_retained=int(c3.sum()),session_C3_padded_gaps=len(left))


def verify_c3(sel,audit):
    cols=['session','start_ms','end_ms','observed_samples','gaze_valid_samples','C0_retained','C3_retained','C3_adjacent_pairs']
    joined=sel.merge(audit[WINDOW_KEYS+cols],on=WINDOW_KEYS,how='left',suffixes=('','_old'),validate='one_to_one',indicator=True)
    if not joined['_merge'].eq('both').all():
        raise ValueError('Missing prior audit window')

    for c in cols:
        np.testing.assert_array_equal(joined[c],joined[c+'_old'],err_msg=f'Prior C3 audit mismatch: {c}')


def analyse_fixations(path,w,meta,gh,dw,cfg,h,reference,old_audit,c3_audit):
    t,xy,p,c3,accepted,wa,speed=read_and_align(path,w,meta,dw)
    if c3_audit is not None:
        verify_c3(wa,c3_audit)

    base=dict(sub=int(meta.subject),grp=meta.grp,session=int(meta.session),age=float(meta.age))
    full=[]
    centers=[]
    durations=[]
    radii=[]
    raw_valid=valid=0
    rows=[]
    features=[]
    for r in accepted:
        i,j,start,end=r['array_row'],r['next_row'],r['start_ms'],r['end_ms']
        tt=t[i:j]
        xx=xy[i:j].copy()
        xx[~(np.isfinite(tt)&(tt>=start)&(tt<end))]=np.nan
        idx_runs=index_runs(xx,tt)
        original_runs=list(gh.runs(xx,tt,1))
        if len(idx_runs)!=len(original_runs):
            raise ValueError('Run count mismatch')

        for run_id,(idx,raw) in enumerate(zip(idx_runs,original_runs)):
            np.testing.assert_array_equal(xx[idx],raw)
            raw_valid+=len(raw)
            if len(raw)<gh.MIN_FIX:
                continue

            a=gh.angles(raw,'rojas')
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    sc,_,_=h.classify_gaze(np.arange(len(a))/gh.FS,a)
            except Exception as e:
                raise RuntimeError(f'{path}: NSLR failure at trial {r["trial"]}, delay {r["delay"]}') from e

            valid+=len(a)
            edges=np.diff(np.r_[False,sc==h.FIXATION,False].astype(int))
            for fix_id,(s,e) in enumerate(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1))):
                seg=a[s:e]
                n=len(seg)
                if n<gh.MIN_FIX:
                    continue

                c=seg.mean(0)
                centers.append(c)
                durations.append(n/gh.FS)
                radii.append(np.median(np.linalg.norm(seg-c,axis=1)))
                ou=gh.ou(seg)
                if ou is not None:
                    full.append(ou)

                ids=i+idx[s:e]
                if not np.all(np.diff(t[ids])==1):
                    raise ValueError('Nonconsecutive fixation timestamps')

                v=c3[ids]
                nv=int(v.sum())
                npairs=int((v[:-1]&v[1:]).sum())
                ms,mp=min_count(n),min_count(n-1)
                eligible=nv>=ms and npairs>=mp
                row=dict(**base,trial=r['trial'],delay=r['delay'],load_code=r['load_code'],run_id=run_id,fixation_id=fix_id,
                    start_ms=int(t[ids[0]]),end_ms=int(t[ids[-1]])+1,start_row=int(ids[0]),end_row_exclusive=int(ids[-1])+1,
                    fixation_samples=n,ou_success=ou is not None,valid_pupil_samples=nv,valid_pupil_pairs=npairs,
                    minimum_samples=ms,minimum_pairs=mp,sample_pct=100*nv/n,pair_pct=100*npairs/(n-1),eligible=eligible,
                    exclusion_reason='' if eligible else ('samples_and_pairs' if nv<ms and npairs<mp else ('samples' if nv<ms else 'pairs')))
                rows.append(row)
                if eligible:
                    f,nc,nd,nz=compute_features(p[ids],v)
                    if nc+nd+nz!=npairs or not np.isfinite(list(f.values())).all():
                        raise ValueError('Invalid pupil features')

                    features.append(dict(**row,n_constriction_pairs=nc,n_dilation_pairs=nd,n_zero_pairs=nz,**f))

    if not full or not valid:
        raise ValueError(f'{path}: No successful OU fits')

    c=np.asarray(centers)
    d=np.asarray(durations)
    dist=np.linalg.norm(c,axis=1)
    sec=valid/gh.FS
    trad=dict(FC_rate=len(c)/sec,OL_ratio=d.sum()/sec,Radius_50=float(np.median(radii)),Dist_CM=float(np.linalg.norm(c.mean(0))))
    for rr in (10,25,50):
        mask=dist<=cfg.AOI_MAX_DEG*rr/100
        trad[f'FC_rate_{rr}']=mask.sum()/sec
        trad[f'OL_ratio_{rr}']=d[mask].sum()/sec

    gaze=dict(**trad,**dict(zip(cfg.OU,np.median(full,axis=0))))

    # Validate regenerated fixations indirectly against all original gaze predictors and audit counts.
    counts=dict(n_delay=len(accepted),valid_delay_samples=raw_valid,processed_samples=valid,n_fix=len(c),n_ou_full=len(full),total_original_fix_s=float(d.sum()),nslr_failed=0)
    for key,value in counts.items():
        np.testing.assert_allclose(value,float(old_audit[key]),rtol=1e-10,atol=1e-9,err_msg=f'{path}: original SIVP audit mismatch: {key}')

    cols=TRAD_FEATURES+OU_FEATURES
    np.testing.assert_allclose([gaze[k] for k in cols],reference[cols].to_numpy(float),rtol=1e-8,atol=1e-10,err_msg=f'{path}: regenerated SIVP features mismatch')
    sel=pd.DataFrame(rows)
    fx=pd.DataFrame(features)
    if fx.empty:
        raise ValueError(f'{path}: No eligible pupil fixations; no subject excluded or imputed silently')

    subj=dict(**base,**fx[PUPIL_FEATURES].median().to_dict())
    summary=dict(**base,csv_file=path.name,**speed,**counts,eligible_pupil_fixations=len(fx),excluded_pupil_fixations=len(sel)-len(fx),
        eligible_fixation_pct=100*len(fx)/len(sel),all_fixation_samples=int(sel.fixation_samples.sum()),
        all_fixation_valid_pupil_samples=int(sel.valid_pupil_samples.sum()),eligible_pupil_samples=int(fx.valid_pupil_samples.sum()),
        eligible_pupil_pairs=int(fx.valid_pupil_pairs.sum()),eligible_no_constriction=int((fx.n_constriction_pairs==0).sum()),
        eligible_no_dilation=int((fx.n_dilation_pairs==0).sum()),old_gaze_features_verified=True,old_c3_windows_verified=len(wa) if c3_audit is not None else 0)
    return fx,sel,subj,summary,wa


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv-dir',type=Path,default=Path('session'))
    parser.add_argument('--summary',type=Path,default=Path('data/sessions_summary.csv'))
    parser.add_argument('--ou-source',type=Path,default=Path('reference'))
    parser.add_argument('--sivp-code',type=Path,default=Path('gaze'))
    parser.add_argument('--audit-source',type=Path,default=Path('reference'))
    parser.add_argument('--output',type=Path,default=Path('results/extracted'))
    parser.add_argument('--subjects',type=int,nargs='+')
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    fixation_tests()
    if args.self_test:
        return

    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        raise ValueError('Output exists and is not empty; choose a new folder')

    gh,dw,cfg=load_sivp(args.sivp_code)
    try:
        import nslr_hmm as h
    except ModuleNotFoundError as e:
        raise SystemExit(f'Missing SIVP dependency: {e}. Install the original SIVP requirements in your environment (including nslr).') from e

    summary=args.summary or (Path('sessions_summary.csv') if Path('sessions_summary.csv').is_file() else args.csv_dir/'sessions_summary.csv')
    f=read_ou(args.ou_source,'delay_end_aligned_500_features.csv')
    keys=f[KEYS]
    if len(f)!=48 or keys.duplicated().any() or keys['sub'].nunique()!=48 or keys.grp.value_counts().to_dict()!={'off':27,'ctrl':21}:
        raise ValueError('Unexpected cohort')

    w=read_ou(args.ou_source,'window_availability.csv')
    w=w[w.status.eq('accepted')].copy()
    old=read_ou(args.ou_source,'extraction_audit.csv')
    if len(w)!=22810 or w.duplicated(WINDOW_KEYS).any() or len(old)!=48 or old.duplicated(KEYS).any():
        raise ValueError('Unexpected original audit')

    s=pd.read_csv(summary)
    s['grp']=s.group.map(GROUP_MAP)
    s=s[s.grp.notna()].rename(columns={'subject':'sub'}).merge(keys,on=KEYS,validate='one_to_one').rename(columns={'sub':'subject'})
    if len(s)!=48:
        raise ValueError('Unexpected session metadata')

    if args.subjects:
        if not set(args.subjects).issubset(set(s.subject.astype(int))):
            raise ValueError('Unknown subject')

        s=s[s.subject.isin(args.subjects)]

    audit_source=args.audit_source
    if audit_source is None:
        audit_source=Path('reference')

    c3audit=read_ou(audit_source,'window_audit.csv') if audit_source is not None else None
    if c3audit is not None and (len(c3audit)!=22810 or c3audit.duplicated(WINDOW_KEYS).any()):
        raise ValueError('Unexpected C3 audit')

    tasks=[]
    for m in s.sort_values('subject').itertuples(index=False):
        path=args.csv_dir/str(m.csv_file)
        if not path.is_file():
            raise FileNotFoundError(path)

        ww=w[(w['sub']==m.subject)&(w.grp==m.grp)]
        ref=f[(f['sub']==m.subject)&(f.grp==m.grp)].iloc[0]
        oa=old[(old['sub']==m.subject)&(old.grp==m.grp)].iloc[0]
        aa=c3audit[(c3audit['sub']==m.subject)&(c3audit.grp==m.grp)] if c3audit is not None else None
        tasks.append((path,ww,m,ref,oa,aa))

    F=[]
    A=[]
    S=[]
    R=[]
    W=[]
    for i,(path,ww,m,ref,oa,aa) in enumerate(tasks,1):
        fx,sel,subj,row,wa=analyse_fixations(path,ww,m,gh,dw,cfg,h,ref,oa,aa)
        F.append(fx)
        A.append(sel)
        S.append(subj)
        R.append(row)
        W.append(wa)
        print(f'[{i}/{len(tasks)}] Subject {m.subject} ({m.grp}): {len(fx)}/{len(sel)} eligible fixations; original gaze features verified',flush=True)

    F=pd.concat(F,ignore_index=True)
    A=pd.concat(A,ignore_index=True)
    S=pd.DataFrame(S)
    R=pd.DataFrame(R)
    W=pd.concat(W,ignore_index=True)
    combined=f.merge(S,on=KEYS,validate='one_to_one')[KEYS+['task','session','age']+PUPIL_FEATURES+TRAD_FEATURES+OU_FEATURES]
    if len(combined)!=len(tasks) or not np.isfinite(combined[PUPIL_FEATURES+TRAD_FEATURES+OU_FEATURES].to_numpy(float)).all():
        raise ValueError('Invalid combined matrix')

    if not args.subjects and (len(A)!=int(old.n_fix.sum()) or len(S)!=48 or len(W)!=22810):
        raise ValueError('Full-cohort counts mismatch')

    args.output.mkdir(parents=True,exist_ok=True)
    for name,df in [('pupil_fixation_features',F),('fixation_selection',A),('pupil_subject_features',S),('pupil_extraction_summary',R),('combined_features',combined),('window_c3_verification',W)]:
        df.to_csv(args.output/(name+'.csv'),index=False)

    info=dict(status='complete',test_subset=bool(args.subjects),subjects=len(S),fixations=len(A),eligible_fixations=len(F),accepted_delay_windows=len(W),
        sivp_code=str(args.sivp_code),sivp_code_sha256=hashlib.sha256(args.sivp_code.read_bytes()).hexdigest() if args.sivp_code.is_file() else None,
        original_features_verified=True,original_audit_counts_verified=True,c3_verified_windows=len(W) if c3audit is not None else 0,
        fs=1000,window_ms=500,minimum_fixation_ms=50,minimum_sample_fraction=.8,minimum_pair_fraction=.8,
        eligibility='ceil(0.8*n) valid pupil samples and ceil(0.8*(n-1)) valid 1-ms pairs per fixation',
        cleaning='C3 full session; finite positive pupil, MAD 16 unscaled, max speed interval 200 ms, gap >75 <2000 ms, pad 50 ms each side',
        rate='Within fixation, consecutive C3-valid samples only; directional mean denominator all valid pairs; absent direction zero',
        aggregation='Feature-wise median over eligible fixations; equal weight per eligible fixation',
        not_applied=['interpolation','baseline correction','filtering','signal normalization','feature screening','classification'],
        note='Original gaze predictors preserved; regenerated gaze audit counts and subject-level features checked; no original per-fixation timestamp export exists, so exact interval identity cannot be independently checked. Pupil eligibility does not change gaze features.')
    (args.output/'run_info.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print(R.groupby('grp').agg(subjects=('sub','size'),fixations=('n_fix','sum'),eligible=('eligible_pupil_fixations','sum')).to_string())
    print(f'Output: {args.output.resolve()}')


if __name__=='__main__':
    main()
