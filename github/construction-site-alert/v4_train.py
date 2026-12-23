"""Fit V4 on development data, log all trials, and freeze deployment weights."""
from datetime import datetime,timezone
from itertools import product
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from v4_model import ROOT,GEOMETRY,protected_features,blend_scores
from v3_training import measures,write_table,sha,write_json

OUT=ROOT/'results/v4_model'
WEIGHTS=ROOT/'weights/v4_policy.joblib'
SEED=20261123
FPR_LIMIT=70/2977


def image_scores(candidates,indices,n):
    s=np.full(n,-1.)
    np.maximum.at(s,indices,candidates)
    return s


def cutoff(scores,truth,fpr):
    negatives=np.sort(scores[truth==0])[::-1]
    i=int(np.floor(len(negatives)*fpr))
    # Strictly above the next excluded negative; tied scores never exceed the budget.
    return float(max(1e-8,np.nextafter(negatives[i],np.inf)))


def make_estimator(family,setting,n):
    if family=='tree':
        return ExtraTreesClassifier(n_estimators=220,min_samples_leaf=int(setting),
                                    class_weight='balanced',random_state=SEED,n_jobs=3)
    features=ColumnTransformer([('geometry',StandardScaler(),slice(0,GEOMETRY)),
                                ('dino','passthrough',slice(GEOMETRY,n))],
                               transformer_weights={'geometry':.45,'dino':12.})
    return make_pipeline(features,LogisticRegression(C=float(setting),class_weight='balanced',
                         random_state=SEED,solver='liblinear',max_iter=1000))


def train_arm(train,val,ext,arm,protected=False,priors=None):
    x=train['X'];y=train['y'];idx=train['idx'];valx=val['X'];external_x=ext['X']
    if protected:
        x,valx,external_x=[protected_features(a) for a in [x,valx,external_x]]
    external=arm=='with_external'
    config=json.loads((OUT/'protocol.json').read_text())
    spec=config['fit_grid']
    families={'tree':spec['ExtraTrees_min_samples_leaf'],'visual':spec['LogisticRegression_C']}
    folds=list(StratifiedGroupKFold(4,shuffle=True,random_state=SEED).split(train['files'],train['truth'],train['groups']))
    records=[];scores={};full_models={}
    for family,settings in families.items():
        for setting in settings:
            oof=np.zeros(len(y),dtype=float)
            x0=x[:,:GEOMETRY] if family=='tree' else x
            xv=valx[:,:GEOMETRY] if family=='tree' else valx
            xe=external_x[:,:GEOMETRY] if family=='tree' else external_x
            for split,(fit_images,holdout_images) in enumerate(folds+[(np.arange(len(train['truth'])),None)]):
                tr=np.isin(idx,fit_images)
                Xtr,Ytr=x0[tr],y[tr]
                if external:Xtr,Ytr=np.vstack([Xtr,xe]),np.r_[Ytr,ext['y']]
                start=time.perf_counter()
                model=make_estimator(family,setting,x.shape[1])
                model.fit(Xtr,Ytr)
                if holdout_images is None:
                    if family=='tree':model.n_jobs=1
                    va_prob=model.predict_proba(xv)[:,1]
                    full_models[(family,setting)]=model
                    records.append(dict(arm=arm,family=family,setting=setting,fold='all_train',
                                        train_pairs=len(Ytr),positive_pairs=int(Ytr.sum()),
                                        image_AP=float(average_precision_score(val['truth'],image_scores(va_prob,val['idx'],len(val['truth'])))),
                                        score_split='validation',seconds=round(time.perf_counter()-start,3)))
                    scores[(family,setting)]=(oof,va_prob)
                else:
                    test=np.isin(idx,holdout_images)
                    assert not set(train['groups'][holdout_images])&set(train['groups'][fit_images])
                    oof[test]=model.predict_proba(x0[test])[:,1]
                    fold_scores=image_scores(oof[test],idx[test],len(train['truth']))[holdout_images]
                    ap=float(average_precision_score(train['truth'][holdout_images],fold_scores))
                    records.append(dict(arm=arm,family=family,setting=setting,fold=split+1,train_pairs=len(Ytr),
                                        positive_pairs=int(Ytr.sum()),image_AP=ap,score_split='train_group_holdout',
                                        seconds=round(time.perf_counter()-start,3)))
            print(arm,family,setting,'fit',flush=True)
    trials=[]
    for weight in spec['fusion_visual_weight']:
        trees=families['tree'] if weight<1 else [None]
        visuals=families['visual'] if weight>0 else [None]
        for leaf,c in product(trees,visuals):
            def combination(which):
                u=scores[('tree',leaf)][which]*(1-weight) if leaf is not None else 0
                v=scores[('visual',c)][which]*weight if c is not None else 0
                return u+v
            channels=[(None,0)] if priors is None else [(None,0)]+list(product(['linear','rescue','corroborate'],[.25,.50,.75]))
            for fusion,beta in channels:
                predictions=[]
                for i,data in enumerate((train,val)):
                    value=combination(i)
                    if fusion:value=blend_scores(value,priors[i],fusion,beta)
                    predictions.append(image_scores(value,data['idx'],len(data['truth'])))
                for budget in spec['validation_negative_FPR_budget']:
                    row=dict(arm=arm,min_leaf=leaf,logistic_C=c,visual_weight=weight,budget=budget)
                    if priors is not None:row.update(protected=protected,late_fusion=fusion,prior_weight=beta)
                    for area,data,score in zip(('oof','val'),(train,val),predictions):
                        threshold=cutoff(score,data['truth'],budget)
                        met=measures(data['truth'],score>=threshold)
                        row.update({f'{area}_{k}':v for k,v in met.items()})
                        row[area+'_threshold']=threshold
                    trials.append(row)
    if priors is not None:
        for row in records:row['protected']=protected
    return trials,records,full_models


def rank(row):
    fp_ok=row['val_FP']/(row['val_FP']+row['val_TN'])<=FPR_LIMIT
    return (fp_ok and row['val_recall']>=17/24,fp_ok,min(row['val_recall'],row['oof_recall']),
            row['val_recall'],row['oof_recall'],-row['val_FP'],-int(0<row['visual_weight']<1),
            -int(row['visual_weight']>0))


def run():
    paths={key:OUT/(key+'_features.npz') for key in ('train','val','external')}
    train,val,ext=[np.load(paths[k]) for k in paths]
    assert train['X'].shape[1]==val['X'].shape[1]==ext['X'].shape[1]==GEOMETRY+768
    assert train['truth'].sum()==37 and val['truth'].sum()==8 and ext['truth'].sum()>=1
    assert set(train['files']).isdisjoint(val['files'])
    all_trials=[];all_runs=[]
    for arm in ('original_only','with_external'):
        trials,runs,models=train_arm(train,val,ext,arm)
        all_trials+=trials;all_runs+=runs
        write_table(OUT/'validation_trials.csv',all_trials)
        write_table(OUT/'fit_runs.csv',all_runs)
        selected=max(trials,key=rank)
        write_json(OUT/(arm+'_best.json'),selected)
        print(arm,'selected',selected,flush=True)
        if arm=='with_external':
            bundle={'kind':'v4','visual_weight':selected['visual_weight'],'threshold':selected['val_threshold'],
                    'config':{'risk_conf':.01,'margin':.15},'selection':selected}
            if selected['min_leaf'] is not None:bundle['tree']=models[('tree',selected['min_leaf'])]
            if selected['logistic_C'] is not None:bundle['visual']=models[('visual',selected['logistic_C'])]
            temp=WEIGHTS.with_suffix('.building')
            joblib.dump(bundle,temp,compress=3);temp.replace(WEIGHTS)
    external_record=[dict(file=str(f),group=str(g),truth=int(t),retained_pairs=int(cnt),
                          supervised_positive_pairs=int(ext['y'][ext['idx']==i].sum()))
                     for i,(f,g,t,cnt) in enumerate(zip(ext['files'],ext['groups'],ext['truth'],ext['count']))]
    write_table(OUT/'external_training_usage.csv',external_record)
    write_json(OUT/'selection_lock.json',{'locked_at':datetime.now(timezone.utc).isoformat(),'selected':selected,
               'weights_sha256':sha(WEIGHTS),'encoder_sha256':sha(ROOT/'weights/v4_dino_encoder.pt'),
               'front_end':{n:sha(ROOT/'weights'/n) for n in ('best.pt','yolo11n.pt')},
               'protocol_sha256':sha(OUT/'protocol.json'),'inputs':{k:sha(p) for k,p in paths.items()},
               'external_manifest_sha256':sha(OUT/'external_inputs.json'),'positive_external_photos':int(sum(ext['truth'])),
               'negative_external_photos':int(sum(ext['truth']==0)),'external_candidate_rows':len(ext['y']),
               'fit_rows':len(all_runs),'threshold_trials':len(all_trials),'OOF':'four-group-fold relation head over original train images; fixed YOLO front end saw original train when trained before V4'})

if __name__=='__main__':
    with threadpool_limits(limits=3):run()
