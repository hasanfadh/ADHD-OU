#!/usr/bin/env python3
"""Audit matched CV outputs and compare descriptively with the original run."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from nested_cv_matched import GROUPS, PROCEDURES, bonferroni
from sklearn.metrics import roc_auc_score, confusion_matrix


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,default=Path('results/matched_cv'))
    ap.add_argument('--baseline',type=Path,default=Path('results/reproduced'))
    a=ap.parse_args(); run,ref=a.run,a.baseline
    info=json.loads((run/'run_info.json').read_text()); assert info['status']=='complete' and info['analysis']=='matched_fixations'
    s=pd.read_csv(run/'classification_summary.csv'); b=pd.read_csv(ref/'classification_summary.csv'); f=pd.read_csv(run/'outer_fold_results.csv'); pred=pd.read_csv(run/'outer_predictions.csv')
    keys=['group','procedure']; expected=[(g,p) for g in GROUPS for p in PROCEDURES]
    assert list(zip(s.group,s.procedure))==expected and len(f)==120 and len(pred)==1152
    for r in f.itertuples(index=False):
        q=pred[(pred.group==r.group)&(pred.procedure==r.procedure)&(pred.outer_fold==r.outer_fold)]
        assert len(q)==r.n_test and q['sub'].is_unique
        tn,fp,fn,tp=confusion_matrix(q.y,q.prediction,labels=[0,1]).ravel()
        np.testing.assert_allclose([roc_auc_score(q.y,q.score), (tp+tn)/len(q),tp/(tp+fn),tn/(tn+fp),2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.],[r.auroc,r.accuracy,r.sensitivity,r.specificity,r.f1],rtol=0,atol=1e-12)
    metrics=['auroc','accuracy','sensitivity','specificity','f1']
    for r in s.itertuples(index=False):
        q=f[(f.group==r.group)&(f.procedure==r.procedure)].sort_values('outer_fold'); assert len(q)==5
        np.testing.assert_allclose(q[metrics].mean(),[getattr(r,c) for c in metrics],rtol=0,atol=1e-12)
        np.testing.assert_allclose(q.auroc,[getattr(r,f'fold_{i}') for i in range(1,6)],rtol=0,atol=1e-12)
    pd.testing.assert_frame_equal(pd.read_csv(run/'outer_splits.csv'),pd.read_csv(ref/'outer_splits.csv'),check_dtype=False)
    pd.testing.assert_frame_equal(s[s.group.eq('pupil')].reset_index(drop=True),b[b.group.eq('pupil')].reset_index(drop=True),check_dtype=False,rtol=1e-8,atol=1e-10)
    print('PASS observed metrics, fixed outer folds, unchanged pupil-only results')
    cmp=b[b.procedure.eq('JOINT')][['group','auroc']].merge(s[s.procedure.eq('JOINT')][['group','auroc']],on='group',suffixes=('_original','_matched'))
    cmp['delta_auroc']=cmp.auroc_matched-cmp.auroc_original
    if (run/'null_nested.npz').exists():
        with np.load(run/'null_nested.npz') as z, np.load(ref/'null_nested.npz') as old:
            n=len(z['mean_auroc']); null=z['mean_auroc']; assert 1<=n<=999 and null.shape==(n,6,4) and np.isfinite(null).all()
            np.testing.assert_array_equal(z['groups'],list(GROUPS)); np.testing.assert_array_equal(z['procedures'],list(PROCEDURES))
            np.testing.assert_allclose(null[:,0,:],old['mean_auroc'][:n,0,:],rtol=0,atol=1e-12)
        pd.testing.assert_frame_equal(pd.read_csv(run/'permuted_labels.csv'),pd.read_csv(ref/'permuted_labels.csv').iloc[:n],check_dtype=False)
        r=pd.read_csv(run/'permutation_results.csv'); assert list(zip(r.group,r.procedure))==expected
        np.testing.assert_allclose(r.observed,s.auroc,rtol=0,atol=1e-12)
        obs=r.observed.to_numpy().reshape(6,4); counts=(null>=obs[None]-1e-12).sum(axis=0).ravel()
        np.testing.assert_array_equal(r.exceedances,counts); np.testing.assert_allclose(r.p,(1+counts)/(n+1),rtol=0,atol=1e-12)
        joint=r.procedure.eq('JOINT'); np.testing.assert_allclose(r.loc[joint,'p_bonferroni_6_groups'],bonferroni(r.loc[joint,'p']),rtol=0,atol=1e-12)
        assert r.loc[~joint,'p_bonferroni_6_groups'].isna().all()
        cmp=cmp.merge(r[joint][['group','p','p_bonferroni_6_groups']],on='group')
        print(f'PASS {n} archived label draws, unchanged pupil-only null, recalculated permutation p-values and Bonferroni')
    else: print('Observed-only run: no permutation inference.')
    cmp.to_csv(run/'matched_comparison.csv',index=False); print(cmp.to_string(index=False))
    print('Deltas are descriptive; not tests of superiority.')

if __name__=='__main__': main()
