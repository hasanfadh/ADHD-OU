#!/usr/bin/env python3
"""Reaggregate the archived fixation intervals using the pupil-eligible subset.
Run from the original ADHD_OU_final root. No new segmentation is performed.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import extract_features as ex


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def aggregate(c, d, r, u, sec, cfg):
    c,d,r,u=map(np.asarray,(c,d,r,u))
    check(len(c)>0 and sec>0 and len(c)==len(d)==len(r)==len(u), 'Invalid fixation arrays')
    dist=np.linalg.norm(c,axis=1)
    f=dict(FC_rate=len(c)/sec,OL_ratio=d.sum()/sec,Radius_50=float(np.median(r)),Dist_CM=float(np.linalg.norm(c.mean(0))))
    for rr in (10,25,50):
        mask=dist<=cfg.AOI_MAX_DEG*rr/100
        f[f'FC_rate_{rr}']=mask.sum()/sec
        f[f'OL_ratio_{rr}']=d[mask].sum()/sec

    return dict(**f,**dict(zip(cfg.OU,np.median(u,axis=0))))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--csv-dir',type=Path,default=Path('session'))
    ap.add_argument('--output',type=Path,default=Path('results/matched_extraction'))
    ap.add_argument('--subjects',type=int,nargs='+',help='Optional smoke test only; not for classification')
    args=ap.parse_args()
    out=args.output
    check(not out.exists() or (out.is_dir() and not any(out.iterdir())), 'Use a new output folder')
    gh,dw,cfg=ex.load_sivp(Path('gaze'))
    src=Path('results/reference_extraction')
    sel=pd.read_csv(src/'fixation_selection.csv')
    pupil=pd.read_csv(src/'pupil_fixation_features.csv')
    base=pd.read_csv('data/combined_features.csv').sort_values('sub').reset_index(drop=True)
    old=pd.read_csv('reference/extraction_audit.csv')
    windows=pd.read_csv('reference/window_availability.csv')
    windows=windows[windows.status.eq('accepted')]
    c3a=pd.read_csv('reference/window_audit.csv')
    meta=pd.read_csv('data/sessions_summary.csv')
    meta['grp']=meta.group.map(ex.GROUP_MAP)
    meta=meta.merge(base[['sub','grp']],left_on=['subject','grp'],right_on=['sub','grp'],validate='one_to_one')
    keys=['sub','grp','session','trial','delay','run_id','fixation_id','start_row','end_row_exclusive']
    check(len(base)==len(meta)==48 and base['sub'].is_unique,'Cohort mismatch')
    check(len(sel)==34576 and sel.eligible.sum()==34159 and sel.ou_success.all(),'Unexpected frozen fixation counts')
    check(not sel.duplicated(keys).any() and not pupil.duplicated(keys).any(),'Duplicate fixation identities')
    pd.testing.assert_frame_equal(sel.loc[sel.eligible,keys].reset_index(drop=True),pupil[keys].reset_index(drop=True),check_dtype=False)
    if args.subjects:
        check(set(args.subjects).issubset(set(base['sub'])),'Unknown subject')
        meta=meta[meta.subject.isin(args.subjects)]

    missing=[str(args.csv_dir/m.csv_file) for m in meta.itertuples() if not (args.csv_dir/m.csv_file).is_file()]
    check(not missing,'Missing raw CSVs: '+', '.join(missing))
    rows=[]
    audits=[]
    fx=[]
    cols=ex.TRAD_FEATURES+ex.OU_FEATURES
    for m in meta.sort_values('subject').itertuples(index=False):
        sid=int(m.subject)
        def subset(df): return df[df['sub'].eq(sid)&df.grp.eq(m.grp)]
        a=subset(sel)
        p=subset(pupil)
        ref=subset(base).iloc[0]
        oa=subset(old).iloc[0]
        t,xy,raw_p,c3,accepted,wa,_=ex.read_and_align(args.csv_dir/m.csv_file,subset(windows),m,dw)
        ex.verify_c3(wa,subset(c3a))
        check(oa.nslr_failed==0,'Unexpected original NSLR failures')
        raw_valid=processed=0
        bounds={}
        for w in accepted:
            i,j=w['array_row'],w['next_row']
            tt=t[i:j]
            xx=xy[i:j].copy()
            xx[~(np.isfinite(tt)&(tt>=w['start_ms'])&(tt<w['end_ms']))]=np.nan
            for rid,r in enumerate(ex.index_runs(xx,tt)):
                raw_valid+=len(r)
                if len(r)>=gh.MIN_FIX:
                    processed+=len(r)
                    bounds[w['trial'],w['delay'],rid]=(i+int(r[0]),i+int(r[-1])+1)

        np.testing.assert_array_equal([len(accepted),raw_valid,processed,len(a)],[oa.n_delay,oa.valid_delay_samples,oa.processed_samples,oa.n_fix])
        c=[]
        d=[]
        rad=[]
        u=[]
        keep=[]
        pv=[]
        for r in a.itertuples(index=False):
            lo,hi=int(r.start_row),int(r.end_row_exclusive)
            n=hi-lo
            blo,bhi=bounds[r.trial,r.delay,r.run_id]
            check(blo<=lo<hi<=bhi and n==r.fixation_samples and n>=gh.MIN_FIX,f'{sid}: invalid fixation interval')
            ts=t[lo:hi]
            gaze=xy[lo:hi]
            check(ts[0]==r.start_ms and ts[-1]+1==r.end_ms and np.all(np.diff(ts)==1) and np.isfinite(gaze).all(),f'{sid}: raw interval mismatch')
            seg=gh.angles(gaze,'rojas')
            center=seg.mean(0)
            ou=gh.ou(seg)
            check(ou is not None and r.ou_success,f'{sid}: OU failure')
            c.append(center)
            d.append(n/gh.FS)
            rad.append(np.median(np.linalg.norm(seg-center,axis=1)))
            u.append(ou)
            v=c3[lo:hi]
            nv=int(v.sum())
            npairs=int((v[:-1]&v[1:]).sum())
            ms,mp=ex.min_count(n),ex.min_count(n-1)
            eligible=nv>=ms and npairs>=mp
            check((nv,npairs,ms,mp,eligible)==(r.valid_pupil_samples,r.valid_pupil_pairs,r.minimum_samples,r.minimum_pairs,r.eligible),f'{sid}: pupil eligibility mismatch')
            keep.append(eligible)
            if eligible:
                f,nc,nd,nz=ex.compute_features(raw_p[lo:hi],v)
                pv.append([*f.values(),nc,nd,nz])
                fx.append(dict(**{k:getattr(r,k) for k in keys},fixation_samples=n,center_x=center[0],center_y=center[1],duration_s=d[-1],radius_50=rad[-1],**f,**dict(zip(cfg.OU,ou))))

        sec=processed/gh.FS
        full=aggregate(c,d,rad,u,sec,cfg)
        np.testing.assert_allclose([full[k] for k in cols],ref[cols].to_numpy(float),rtol=1e-8,atol=1e-10,err_msg=f'{sid}: original gaze mismatch')
        np.testing.assert_allclose(sum(d),oa.total_original_fix_s,rtol=1e-10,atol=1e-9)
        np.testing.assert_allclose(pv,p[ex.PUPIL_FEATURES+['n_constriction_pairs','n_dilation_pairs','n_zero_pairs']].to_numpy(float),rtol=1e-10,atol=1e-10,err_msg=f'{sid}: pupil fixation mismatch')
        np.testing.assert_allclose(p[ex.PUPIL_FEATURES].median().to_numpy(float),ref[ex.PUPIL_FEATURES].to_numpy(float),rtol=1e-10,atol=1e-10)
        keep=np.asarray(keep,dtype=bool)
        check(keep.sum()>0,'No common fixations')

        # Denominator stays original processed observation time, not fixation-only duration.
        matched=aggregate(*(np.asarray(x)[keep] for x in (c,d,rad,u)),sec,cfg)
        result=ref.to_dict()
        result.update(matched)
        rows.append(result)
        audits.append(dict(sub=sid,grp=m.grp,original_fixations=len(a),matched_fixations=int(keep.sum()),excluded_fixations=int((~keep).sum()),pupil_fixations=int(keep.sum()),traditional_fixations=int(keep.sum()),ou_fixations=int(keep.sum()),processed_samples=processed,observation_seconds=sec,original_fixation_seconds=sum(d),matched_fixation_seconds=float(np.asarray(d)[keep].sum()),baseline_gaze_verified=True,pupil_verified=True,c3_verified=True))
        print(f'PASS subject {sid}: {keep.sum()}/{len(a)} matched; baseline gaze and pupil verified',flush=True)

    features=pd.DataFrame(rows)[base.columns]
    audit=pd.DataFrame(audits)
    fxd=pd.DataFrame(fx)
    if not args.subjects:
        check(len(features)==48 and audit.original_fixations.sum()==34576 and audit.matched_fixations.sum()==len(fxd)==34159,'Full cohort mismatch')

    check(np.isfinite(features[ex.PUPIL_FEATURES+cols].to_numpy(float)).all(),'Invalid features')
    out.mkdir(parents=True,exist_ok=True)
    for name,df in [('combined_features',features),('matched_fixation_audit',audit),('matched_fixation_features',fxd)]:
        df.to_csv(out/(name+'.csv'),index=False)

    info=dict(status='complete',analysis='matched_fixations',test_subset=bool(args.subjects),subjects=len(features),matched_fixations=int(audit.matched_fixations.sum()),original_fixations=int(audit.original_fixations.sum()),denominator='original processed gaze observation duration (unchanged)',pupil_features='archived subject values verified from raw samples',fixations='frozen fixation_selection.csv intervals; C3 and eligibility independently verified; no new NSLR segmentation',input_sha256=hashlib.sha256((out/'combined_features.csv').read_bytes()).hexdigest())
    (out/'run_info.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print(audit.groupby('grp')[['original_fixations','matched_fixations','excluded_fixations']].sum().to_string())

if __name__=='__main__':
    main()
