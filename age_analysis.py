"""Retained-subject age analysis; run after cohort selection, before feature extraction.
Does not modify classification data, folds, models or permutation results.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats


def analyze(sessions, cohort, splits, output):
    meta = pd.read_csv(sessions)

    # Same eligibility as the final cohort: off-medication or control, valid vertical gaze.
    retained = meta.loc[meta['group'].isin(['off-ADHD', 'Ctrl']) & meta['valid_y'].gt(0),
                        ['subject', 'group', 'session', 'age']].rename(columns={'subject':'sub','group':'grp'})
    retained['grp'] = retained['grp'].map({'off-ADHD':'off','Ctrl':'ctrl'})
    cols = ['sub','grp','session','age']
    retained = retained[cols].sort_values('sub').reset_index(drop=True)
    reference = pd.read_csv(cohort, usecols=cols)[cols].sort_values('sub').reset_index(drop=True)
    pd.testing.assert_frame_equal(retained, reference, check_dtype=False)
    if not retained['sub'].is_unique or retained.grp.value_counts().to_dict() != {'off':27,'ctrl':21}:
        raise ValueError('Unexpected retained cohort')

    if not np.isfinite(retained.age.to_numpy(float)).all():
        raise ValueError('Missing or non-finite age')

    fold = pd.read_csv(splits)[['sub','y']].sort_values('sub').reset_index(drop=True)
    expected = retained[['sub']].assign(y=retained.grp.eq('off').astype(int))
    pd.testing.assert_frame_equal(fold, expected, check_dtype=False)
    a = retained.loc[retained.grp.eq('off'),'age'].to_numpy(float)
    b = retained.loc[retained.grp.eq('ctrl'),'age'].to_numpy(float)
    summary = pd.DataFrame([dict(group=g,n=len(x),mean_age=x.mean(),sd_age=x.std(ddof=1),min_age=x.min(),max_age=x.max())
                            for g,x in [('ADHD',a),('Control',b),('Total',np.r_[a,b])]])

    # Two-sided Welch test, ADHD minus control. No decision about residualization is based on p.
    test = stats.ttest_ind(a,b,equal_var=False,alternative='two-sided')
    va,vb = a.var(ddof=1)/len(a),b.var(ddof=1)/len(b)
    df = (va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1))
    diff = a.mean()-b.mean()
    margin = stats.t.ppf(.975,df)*np.sqrt(va+vb)
    result = pd.DataFrame([dict(test='Welch two-sided t-test',contrast='ADHD minus Control',mean_difference=diff,t_statistic=float(test.statistic),df=df,p_value=float(test.pvalue),ci95_lower=diff-margin,ci95_upper=diff+margin,alpha=.05,significant=bool(test.pvalue<.05))])
    counts = pd.crosstab(retained.age,retained.grp).rename(columns={'off':'ADHD','ctrl':'Control'})[['ADHD','Control']].reset_index()
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f'Use a new/empty output directory: {output}')

    for name,table in [('age_summary',summary),('age_welch_test',result),('age_distribution',counts)]:
        table.to_csv(output/f'{name}.csv',index=False)

    info = {'status':'complete','n_subjects':len(retained),'cohort_verified':True,'fold_subject_labels_verified':True,
            'analysis':'Additional exploratory demographic analysis, added after classification results were inspected.',
            'classification_unchanged':True,'age_residualization_not_conditional_on_test':True,
            'classification_bonferroni_family':24,'age_test_scope':'Separate exploratory demographic test; not a classification hypothesis.',
            'input_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (sessions,cohort,splits)}}
    (output/'age_analysis_info.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print('PASS: retained cohort, ages and outer-fold subject labels verified')
    print(summary.to_string(index=False))
    print(result.to_string(index=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sessions',type=Path,default=Path('data/sessions_summary.csv'))
    p.add_argument('--cohort',type=Path,default=Path('data/combined_features.csv'))
    p.add_argument('--outer-splits',type=Path,default=Path('reference/outer_splits.csv'))
    p.add_argument('--output',type=Path,default=Path('results/age_analysis'))
    a=p.parse_args()
    analyze(a.sessions,a.cohort,a.outer_splits,a.output)

if __name__=='__main__':
    main()
