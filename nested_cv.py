#!/usr/bin/env python3
"""Nested 5x4 CV for the matched-fixation analysis. No feature selection.
Dependencies: numpy, pandas, scikit-learn, threadpoolctl.
"""
import argparse, itertools, json, zipfile, os, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_auc_score, confusion_matrix
from threadpoolctl import threadpool_limits
MODELS=('LR','SVM','KNN')
GRID={'LR':[{'C':c} for c in [.1,1,10]],'SVM':[{'C':c,'gamma':g} for c,g in itertools.product([.1,1,10],['scale',.1,1])],'KNN':[{'n_neighbors':k,'weights':w} for k,w in itertools.product([3,5,7],['uniform','distance'])]}
GROUPS={'pupil':['pupil'],'traditional':['traditional'],'ou':['ou'],'pupil_traditional':['pupil','traditional'],'pupil_ou':['pupil','ou'],'traditional_ou':['traditional','ou']}
CONFIGS=[(m,p) for m in MODELS for p in GRID[m]]
MI={m:np.array([i for i,(mm,_) in enumerate(CONFIGS) if mm==m]) for m in MODELS}

def read(path,name):
    path=Path(path)
    if path.is_dir():
        return pd.read_csv(path/name)

    if path.suffix.lower()=='.csv':
        if path.name!=name:
            raise ValueError(f'Expected {name}, got {path}')

        return pd.read_csv(path)

    with zipfile.ZipFile(path) as z:
        matches=[n for n in z.namelist() if n.rsplit('/',1)[-1]==name]
        if len(matches)!=1:
            raise ValueError(f'{name}: {matches}')

        return pd.read_csv(z.open(matches[0]))
    
def preprocess(x,age,tr,no_age=False):
    a=np.c_[np.ones(len(age)),age]
    r=x.copy() if no_age else x-a@np.linalg.lstsq(a[tr],x[tr],rcond=None)[0]
    q1,q3=np.quantile(r[tr],[.25,.75],axis=0)
    w=np.clip(r,q1-3*(q3-q1),q3+3*(q3-q1))
    return StandardScaler().fit(w[tr]).transform(w)

def auc(y,s):
    a=s[y==1,None]
    b=s[None,y==0]
    return ((a>b).sum()+.5*(a==b).sum())/(a.size*b.size)

def model(m,p):
    if m=='LR':
        return LogisticRegression(**p,class_weight='balanced',max_iter=5000,random_state=71)

    if m=='SVM':
        return SVC(**p,class_weight='balanced',kernel='rbf',random_state=71)

    return KNeighborsClassifier(**p,metric='euclidean',n_jobs=1)

def bonferroni(p):
    p = np.asarray(p, dtype=float)
    return np.minimum(1.0, len(p) * p)


def adjust_primary(results):
    results = results.drop(columns=['p_holm_6_groups', 'p_bonferroni_6_groups'], errors='ignore').copy()
    primary = results.procedure.eq('JOINT')
    require(results.loc[primary, 'group'].tolist() == list(GROUPS), 'Expected six JOINT tests in group order')
    require(results.p.between(0, 1).all(), 'Invalid permutation p-values')
    results['p_bonferroni_6_groups'] = np.nan
    results.loc[primary, 'p_bonferroni_6_groups'] = bonferroni(results.loc[primary, 'p'])
    return results


def correction_only(source, output):
    """Recalculate only adjusted p-values from a completed archived run."""
    import hashlib, shutil
    source, output = Path(source), Path(output)
    require(source.is_dir(), 'Correction-only source must be an extracted run directory')
    require(source.resolve() != output.resolve(), 'Use a different output directory')
    require(not output.exists() or not list(output.iterdir()), 'Output must be empty')
    info = json.loads((source/'run_info.json').read_text(encoding='utf-8'))
    require(info.get('status') == 'complete', 'Source run is not complete')
    r = pd.read_csv(source/'permutation_results.csv')
    expected = list(itertools.product(GROUPS, PROCEDURES))
    require(list(zip(r.group, r.procedure)) == expected, 'Unexpected result order')
    with np.load(source/'null_nested.npz') as archive:
        require(archive['groups'].tolist() == list(GROUPS) and archive['procedures'].tolist() == list(PROCEDURES), 'Null archive schema mismatch')
        null = archive['mean_auroc']

    n = len(null)
    require(null.shape == (999, len(GROUPS), len(PROCEDURES)) and np.isfinite(null).all() and info.get('permutations') == n, 'Expected complete 999-permutation archive')
    summary = pd.read_csv(source/'classification_summary.csv')
    require(list(zip(summary.group, summary.procedure)) == expected, 'Classification summary order mismatch')
    np.testing.assert_allclose(r.observed, summary.auroc, rtol=0, atol=1e-12)
    counts = (null >= r.observed.to_numpy().reshape(null.shape[1:])[None] - 1e-12).sum(axis=0).ravel()
    np.testing.assert_array_equal(r.exceedances, counts)
    np.testing.assert_allclose(r.p, (1+counts)/(n+1), rtol=0, atol=1e-12)
    result = adjust_primary(r)
    output.mkdir(parents=True, exist_ok=True)

    # Preserve every archived run file except the correction table and metadata.
    for path in source.iterdir():
        if path.is_file() and path.name not in ('permutation_results.csv', 'run_info.json'):
            shutil.copy2(path, output/path.name)

    result.to_csv(output/'permutation_results.csv', index=False)
    info['previous_correction'] = info['correction']
    info['correction'] = CORRECTION
    info['correction_only'] = dict(training_rerun=False, permutations_rerun=False,
        source_directory=str(source), source_run_info_sha256=hashlib.sha256((source/'run_info.json').read_bytes()).hexdigest(),
        source_permutation_results_sha256=hashlib.sha256((source/'permutation_results.csv').read_bytes()).hexdigest(),
        correction_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

    # script_sha256 and elapsed_seconds still describe the original classification run.
    (output/'run_info.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print('BONFERRONI CORRECTION ONLY (999 archived permutations; no training)\n'+result[result.procedure.eq('JOINT')].to_string(index=False), flush=True)
    print(f'Output: {output.resolve()}', flush=True)

PROCEDURES=(*MODELS,'JOINT')
CORRECTION='Bonferroni across six JOINT tests; per-classifier p-values unadjusted exploratory'
STATE=None
LIMIT=None

def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def load(args):
    d=read(args.input,'combined_features.csv').sort_values('sub').reset_index(drop=True)
    old=read(args.reference,'delay_end_aligned_500_features.csv').sort_values('sub').reset_index(drop=True)
    schema=read(args.reference,'feature_schema.csv')
    ref=read(args.reference,'outer_splits.csv')
    require(d.shape==(48,38) and d['sub'].is_unique and d.grp.value_counts().to_dict()=={'off':27,'ctrl':21},'Unexpected cohort')
    require(d[['sub','grp','task']].equals(old[['sub','grp','task']]),'SIVP cohort mismatch')

    # The matched gaze features deliberately differ from the original gaze features.
    # Require a complete, audited matched extraction instead of equality to old gaze predictors.
    import hashlib
    src=Path(args.input)
    require(src.is_file() and src.name=='combined_features.csv','Use the matched extraction combined_features.csv')
    meta=json.loads((src.parent/'run_info.json').read_text(encoding='utf-8'))
    require(meta.get('analysis')=='matched_fixations' and meta.get('status')=='complete' and not meta.get('test_subset') and meta.get('subjects')==48 and meta.get('matched_fixations')==34159,'Full matched extraction required')
    require(meta.get('input_sha256')==hashlib.sha256(src.read_bytes()).hexdigest(),'Matched feature hash mismatch')
    a=pd.read_csv(src.parent/'matched_fixation_audit.csv').sort_values('sub').reset_index(drop=True)
    baseline=pd.read_csv('data/combined_features.csv').sort_values('sub').reset_index(drop=True)
    frozen=pd.read_csv('results/reference_extraction/fixation_selection.csv').groupby(['sub','grp'],as_index=False).agg(original_fixations=('eligible','size'),matched_fixations=('eligible','sum')).sort_values('sub').reset_index(drop=True)
    pd.testing.assert_frame_equal(a[frozen.columns],frozen,check_dtype=False)
    for c in ('pupil_fixations','traditional_fixations','ou_fixations'):
        require(a[c].equals(a.matched_fixations),'Fixation counts differ across families')

    require(a[['baseline_gaze_verified','pupil_verified','c3_verified']].eq(True).all().all(),'Extraction audit failed')
    unchanged=['sub','grp','task','session','age']+[c for c in baseline if c.startswith('pupil_')]
    pd.testing.assert_frame_equal(d[unchanged],baseline[unchanged],check_dtype=False,rtol=1e-12,atol=1e-12)

    # Frozen feature schema preserves original numerical column order.
    names=list(schema.feature)
    require(len(names)==len(set(names))==33,'Expected 33 distinct features')
    families=dict(zip(schema.feature,schema.family))
    require({f:list(families.values()).count(f) for f in ('pupil','traditional','ou')}=={'pupil':9,'traditional':10,'ou':14},'Feature family mismatch')
    features={g:[n for n in names if families[n] in fs] for g,fs in GROUPS.items()}
    cols=[np.array([names.index(n) for n in ns]) for ns in features.values()]
    x=d[names].to_numpy(float)
    age=d.age.to_numpy(float)
    y=d.grp.eq('off').to_numpy(int)
    sub=d['sub'].to_numpy(int)
    require(np.isfinite(x).all() and np.isfinite(age).all(),'Nonfinite features/age; no imputation planned')
    splits=list(StratifiedKFold(5,shuffle=True,random_state=71).split(x,y))
    rows=[]
    for f,(tr,te) in enumerate(splits,1):
        rows.extend(dict(sub=int(sub[i]),fold=f,y=int(y[i])) for i in te)

    folds=pd.DataFrame(rows)
    require(folds.sort_values('sub').reset_index(drop=True).equals(ref[['sub','fold','y']].sort_values('sub').reset_index(drop=True)),'Frozen outer folds mismatch')
    perms=read(args.reference,'permuted_labels.csv')
    require(len(perms)>=args.permutations and list(perms.columns)==['permutation',*map(str,sub)],'Archived permutation dimensions/order mismatch')
    require(np.array_equal(perms.permutation,np.arange(1,len(perms)+1)),'Permutation IDs mismatch')
    perms=perms.iloc[:args.permutations].copy()
    yp=perms.iloc[:,1:].to_numpy(int)
    require(np.isin(yp,[0,1]).all(),'Invalid labels')

    # Reproduce previous RNG to independently verify all requested label draws.
    rng=np.random.default_rng(20261214)
    for k in range(len(yp)):
        check=y.copy()
        for _,te in splits:
            check[te]=rng.permutation(y[te])

        require(np.array_equal(check,yp[k]),f'Archived label draw {k+1} mismatch')

    return dict(x=x,age=age,sub=sub,splits=splits,cols=cols,features=features,outer_z=[preprocess(x,age,tr) for tr,_ in splits]),y,folds,perms,yp

def init(state):
    global STATE,LIMIT
    STATE=state
    LIMIT=threadpool_limits(limits=1)

def choose(means,candidates):
    # Same deterministic tie rule as earlier pipeline: first grid index.
    return int(candidates[np.argmax(np.round(means[candidates],12))])

def score(est,m,x):
    return est.predict_proba(x)[:,1] if m=='KNN' else est.decision_function(x)

def evaluate(y,details=False):
    st=STATE
    x,age,sub,cols=(st[k] for k in ('x','age','sub','cols'))
    result=np.empty((len(GROUPS),len(PROCEDURES),5))
    ir=[]
    sr=[]
    fr=[]
    pr=[]
    for f,(tr,te) in enumerate(st['splits'],1):
        inner=[]

        # Rebuild stratified inner folds on current outer training labels (also for permutations).
        for j,(a,b) in enumerate(StratifiedKFold(4,shuffle=True,random_state=71).split(x[tr],y[tr]),1):
            it,iv=tr[a],tr[b]
            require(not np.intersect1d(it,iv).size and not np.intersect1d(np.r_[it,iv],te).size,'Fold overlap')
            require(len(np.unique(y[it]))==len(np.unique(y[iv]))==2,'Single-class fold')
            inner.append((it,iv,preprocess(x,age,it)))
            if details:
                sr.extend(dict(outer_fold=f,inner_fold=j,sub=int(sub[i]),y=int(y[i]),role=role) for role,indices in [('train',it),('validation',iv)] for i in indices)

        for g,group in enumerate(GROUPS):
            c=cols[g]
            vals=np.empty((len(CONFIGS),4))
            for j,(it,iv,z) in enumerate(inner):
                a,b=z[it][:,c],z[iv][:,c]
                for k,(m,p) in enumerate(CONFIGS):
                    est=model(m,p).fit(a,y[it])
                    vals[k,j]=auc(y[iv],score(est,m,b))

            means=vals.mean(axis=1)
            picked=[choose(means,MI[m]) for m in MODELS]
            joint=choose(means,np.arange(len(CONFIGS)))
            require(joint in picked,'Joint selection mismatch')
            if details:
                ir.extend(dict(group=group,outer_fold=f,config_index=k,model=m,params=json.dumps(p),mean_inner_auroc=means[k],selected_per_classifier=k in picked,selected_joint=k==joint,**{f'inner_{i+1}':v for i,v in enumerate(vals[k])}) for k,(m,p) in enumerate(CONFIGS))

            z=st['outer_z'][f-1]
            a,b=z[tr][:,c],z[te][:,c]
            fitted={}

            # Refit each per-classifier winner once, reuse selected classifier for JOINT.
            for k in picked:
                m,p=CONFIGS[k]
                est=model(m,p).fit(a,y[tr])
                s=score(est,m,b)
                fitted[k]=(auc(y[te],s),s,est.predict(b) if details else None)

            for h,(proc,k) in enumerate(zip(PROCEDURES,[*picked,joint])):
                m,p=CONFIGS[k]
                au,s,pred=fitted[k]
                result[g,h,f-1]=au
                if details:
                    tn,fp,fn,tp=confusion_matrix(y[te],pred,labels=[0,1]).ravel()
                    fr.append(dict(group=group,procedure=proc,outer_fold=f,model=m,params=json.dumps(p),config_index=k,n_train=len(tr),n_test=len(te),n_features=len(c),inner_auroc=means[k],auroc=au,accuracy=(tp+tn)/len(te),sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,tn=tn,fp=fp,fn=fn,tp=tp))
                    pr.extend(dict(group=group,procedure=proc,outer_fold=f,model=m,params=json.dumps(p),sub=int(sub[i]),y=int(yy),score=float(ss),prediction=int(pp)) for i,yy,ss,pp in zip(te,y[te],s,pred))

    return result,(ir,sr,fr,pr)

def run_one(item):
    i,y=item
    r,_=evaluate(y)
    return i,r.mean(axis=2)

def output_observed(out,obs,details,st):
    ir,sr,fr,pr=map(pd.DataFrame,details)
    for name,df in [('inner_search',ir),('inner_splits',sr),('outer_fold_results',fr),('outer_predictions',pr)]:
        df.to_csv(out/(name+'.csv'),index=False)

    summary=[]
    for g,group in enumerate(GROUPS):
        for h,proc in enumerate(PROCEDURES):
            r=fr[(fr.group==group)&(fr.procedure==proc)].sort_values('outer_fold')
            p=pr[(pr.group==group)&(pr.procedure==proc)]
            require(len(p)==48 and p['sub'].is_unique,'OOF coverage invalid')
            for f in range(1,6):
                q=p[p.outer_fold==f]
                require(np.isclose(roc_auc_score(q.y,q.score),obs[g,h,f-1]),'AUROC audit failed')

            summary.append(dict(group=group,procedure=proc,n_features=len(st['features'][group]),features=';'.join(st['features'][group]),auroc=obs[g,h].mean(),fold_sd=obs[g,h].std(ddof=1),**{m:r[m].mean() for m in ['accuracy','sensitivity','specificity','f1']},selected_models=';'.join(r.model),**{f'fold_{i+1}':v for i,v in enumerate(obs[g,h])}))

    summary=pd.DataFrame(summary)
    summary.to_csv(out/'classification_summary.csv',index=False)
    pairs=[('pupil','pupil_ou'),('traditional','traditional_ou'),('pupil','pupil_traditional'),('traditional','pupil_traditional'),('ou','pupil_ou'),('ou','traditional_ou'),('pupil_traditional','pupil_ou')]
    delta=[]
    for a,b in pairs:
        i,j=list(GROUPS).index(a),list(GROUPS).index(b)
        for h,proc in enumerate(PROCEDURES):
            diff=obs[j,h]-obs[i,h]
            delta.append(dict(baseline=a,comparison=b,procedure=proc,baseline_auroc=obs[i,h].mean(),comparison_auroc=obs[j,h].mean(),delta_auroc=diff.mean(),**{f'fold_{k+1}_delta':v for k,v in enumerate(diff)}))

    pd.DataFrame(delta).to_csv(out/'descriptive_deltas.csv',index=False)
    print('OBSERVED (mean outer-fold AUROC)\n'+summary.pivot(index='group',columns='procedure',values='auroc').reindex(index=list(GROUPS),columns=list(PROCEDURES)).to_string(),flush=True)

def main():
    import csv,hashlib,sklearn
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',default='results/matched_extraction/combined_features.csv')
    ap.add_argument('--reference',default='reference')
    ap.add_argument('--output',default='results/matched_cv')
    ap.add_argument('--permutations',type=int,default=999,help='0 for observed only; 1-999 reuse archived draws')
    ap.add_argument('--jobs',type=int,default=min(4,os.cpu_count() or 1))
    ap.add_argument('--correction-only', type=Path, metavar='RUN_DIR', help='Reuse completed 999-permutation results; no model training or permutation rerun')
    args=ap.parse_args()
    if args.correction_only is not None:
        correction_only(args.correction_only, args.output)
        return

    require(0<=args.permutations<=999 and args.jobs>=1,'Use 0-999 permutations and positive jobs')
    start=time.monotonic()
    with threadpool_limits(limits=1):
        st,y,folds,perms,yp=load(args)

    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    require(not list(out.iterdir()),'Output must be empty; use a new directory')
    info=dict(status='running',n_subjects=48,labels={'off':1,'ctrl':0},groups=st['features'],input_files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in ([Path(args.input)] if Path(args.input).is_file() else [Path(args.input)/'combined_features.csv'])+[Path(args.reference)/n for n in ('delay_end_aligned_500_features.csv','feature_schema.csv','outer_splits.csv','permuted_labels.csv')]},script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),preprocessing='Training-only OLS age residualization, 3 IQR winsorization, StandardScaler, fit separately at inner and outer levels; no missing features',screening='none; frozen feature schema includes names and families only',feature_selection='none',outer_cv='original fixed stratified 5 folds verified against frozen reference',inner_cv='stratified 4-fold reconstructed within outer training per label draw; same splits across groups',cv_seed=71,grids=GRID,lr_max_iter=5000,selection='inner mean AUROC, round 12 decimals and first configuration for ties; JOINT selects across 18 candidates in each outer fold',primary_statistic='unweighted mean outer AUROC of JOINT, NOT max outer AUROC across classifiers',secondary='separate nested LR/SVM/KNN; mean fold accuracy/sensitivity/specificity/F1 using native predict; sample fold SD ddof=1',scores='LR/SVM decision_function; KNN positive-class probability',permutations=args.permutations,permutation_seed=20261214,permutation='exact archived within-outer-fold label shuffles verified against original RNG; rebuild inner folds and rerun entire model selection',p_value='(1+count(null>=observed-1e-12))/(B+1)',correction=CORRECTION,limitations='Assume within-outer-fold label exchangeability; not age-conditional inference; not incremental-value significance. Cohort reused in prior explorations; no independent validation. Deltas descriptive only.',versions={'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'python':__import__('sys').version},jobs=args.jobs)
    info.update(analysis='matched_fixations',extraction_metadata=str(Path(args.input).parent/'run_info.json'),matched_fixations=34159,original_fixations=34576,observation_denominator='original processed gaze observation duration')
    def save_info(): (out/'run_info.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    save_info()
    folds.to_csv(out/'outer_splits.csv',index=False)
    perms.to_csv(out/'permuted_labels.csv',index=False)
    print('Verified 48 subjects, common fixation counts, unchanged pupil features, 33 finite predictors, original outer folds, archived permutation labels.',flush=True)
    init(st)
    require(auc(np.array([0,1,0,1]),np.array([1,2,2,2]))==roc_auc_score([0,1,0,1],[1,2,2,2]),'AUROC self-check failed')
    obs,details=evaluate(y,True)
    output_observed(out,obs,details,st)
    if args.permutations:
        null=np.empty((args.permutations,len(GROUPS),len(PROCEDURES)))
        items=list(enumerate(yp,1))
        t=time.monotonic()

        # Incremental null CSV records completed iterations; no automatic resume.
        with (out/'null_auroc.csv').open('w',newline='',encoding='utf-8') as file:
            writer=csv.writer(file)
            writer.writerow(['permutation',*[f'{g}__{p}' for g in GROUPS for p in PROCEDURES]])
            def consume(iterator):
                for i,r in iterator:
                    null[i-1]=r
                    writer.writerow([i,*r.ravel()])
                    file.flush()
                    if i==1 or i%25==0 or i==args.permutations:
                        print(f'Permutation {i}/{args.permutations}, {time.monotonic()-t:.1f}s elapsed',flush=True)

            if args.jobs==1:
                consume(map(run_one,items))
            else:
                with ProcessPoolExecutor(max_workers=args.jobs,initializer=init,initargs=(st,)) as pool:
                    consume(pool.map(run_one,items,chunksize=1))

        np.savez_compressed(out/'null_nested.npz',mean_auroc=null,groups=np.array(list(GROUPS)),procedures=np.array(PROCEDURES))
        rows=[]
        for g,group in enumerate(GROUPS):
            for h,proc in enumerate(PROCEDURES):
                val=obs[g,h].mean()
                v=null[:,g,h]
                exc=int(np.sum(v>=val-1e-12))
                rows.append(dict(group=group,procedure=proc,observed=val,null_mean=v.mean(),null_p95=np.quantile(v,.95),exceedances=exc,p=(1+exc)/(args.permutations+1)))

        results=adjust_primary(pd.DataFrame(rows))
        primary=results.procedure.eq('JOINT')
        results.to_csv(out/'permutation_results.csv',index=False)
        print('PRIMARY PERMUTATION RESULTS\n'+results[primary].to_string(index=False),flush=True)

    info.update(status='complete',elapsed_seconds=time.monotonic()-start)
    save_info()
    print(f'Output: {out.resolve()}',flush=True)

if __name__=='__main__':
    main()
