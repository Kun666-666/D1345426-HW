import json
import sys
from datetime import datetime,timezone
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from v4_train import OUT,ROOT,WEIGHTS,train_arm,rank,sha,write_json,write_table
from v4_train_features import original
from v4_model import prior_data

def run():
    paths={k:OUT/(k+'_features.npz') for k in ('train','val','external')}
    train,val,ext=[np.load(p) for p in paths.values()]
    source=json.loads((OUT/'external_inputs.json').read_text(encoding='utf8'))
    assert len(source)==len(ext['truth']) and all('elcosh_77' not in str(s['group']).lower() for s in source)
    priors=[]
    for split,data in [('train',train),('val',val)]:
        recs=original(split)
        cut=np.r_[0,np.cumsum(data['count'])]
        prior=prior_data(recs,[data['box'][cut[i]:cut[i+1]] for i in range(len(recs))])
        assert len(prior)==len(data['X'])
        priors.append(prior)
    control_path=OUT/'round2_development_control.json'
    stamp=[sha(paths['train']),sha(paths['val']),sha(OUT/'protocol_round2.json')]
    cached=json.loads(control_path.read_text(encoding='utf8')) if control_path.exists() else {}
    use_cache=cached.get('input_hashes')==stamp
    if use_cache and '--control-only' in sys.argv:
        print('Verified unchanged control inputs.',flush=True)
        return
    runs=cached['runs'] if use_cache else []
    trials=cached['trials'] if use_cache else []
    selected=None;selected_models=None
    arms=['with_external'] if use_cache else ['original_only','with_external']
    for arm in arms:
        controls=[]
        for protected in (False,True):
            t,r,m=train_arm(train,val,ext,arm,protected,priors)
            runs+=r;trials+=t;controls+=t
            candidate=max(t,key=rank)
            if arm=='with_external' and (selected is None or rank(candidate)>rank(selected)):
                selected=candidate;selected_models=m
            write_table(OUT/'fit_runs.csv',runs)
            write_table(OUT/'validation_trials.csv',trials)
            print('candidate',arm,protected,candidate,flush=True)
        write_json(OUT/(arm+'_best.json'),max(controls,key=rank))
        if arm=='original_only':
            write_json(control_path,dict(input_hashes=stamp,runs=runs,trials=trials))
            if '--control-only' in sys.argv:return
    assert selected
    bundle={'kind':'v4','visual_weight':selected['visual_weight'],'threshold':selected['val_threshold'],
            'late_fusion':selected['late_fusion'],'prior_weight':selected['prior_weight'],'protected':selected['protected'],
            'config':{'risk_conf':.01,'margin':.15},'selection':selected}
    if selected['min_leaf'] is not None:bundle['tree']=selected_models[('tree',selected['min_leaf'])]
    if selected['logistic_C'] is not None:bundle['visual']=selected_models[('visual',selected['logistic_C'])]
    tmp=WEIGHTS.with_suffix('.building')
    joblib.dump(bundle,tmp,compress=3);tmp.replace(WEIGHTS)
    usage=[dict(file=str(f),group=str(g),truth=int(t),retained_pairs=int(cnt),supervised_positive_pairs=int(ext['y'][ext['idx']==i].sum()))
           for i,(f,g,t,cnt) in enumerate(zip(ext['files'],ext['groups'],ext['truth'],ext['count']))]
    write_table(OUT/'external_training_usage.csv',usage)
    write_json(OUT/'selection_lock.json',dict(locked_at=datetime.now(timezone.utc).isoformat(),selected=selected,
        round=2,weights_sha256=sha(WEIGHTS),encoder_sha256=sha(ROOT/'weights/v4_dino_encoder.pt'),
        front_end={n:sha(ROOT/'weights'/n) for n in ['best.pt','yolo11n.pt','relation_v2.joblib']},
        protocol_sha256=sha(OUT/'protocol.json'),extension_sha256=sha(OUT/'protocol_round2.json'),
        inputs={k:sha(p) for k,p in paths.items()},external_manifest_sha256=sha(OUT/'external_inputs.json'),
        positive_external_photos=int(sum(ext['truth'])),negative_external_photos=int(sum(ext['truth']==0)),
        external_candidate_rows=len(ext['y']),source_groups=sorted(set(ext['groups'].tolist())),fit_rows=len(runs),threshold_trials=len(trials)))
    print('FROZEN',selected,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=3):run()
