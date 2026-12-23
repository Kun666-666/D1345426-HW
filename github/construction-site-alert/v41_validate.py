"""Repeat the V4.1 validation-only experiments without changing deployment weights."""
import csv
import json
from pathlib import Path
from tempfile import mkdtemp

import joblib
import numpy as np
from v4_model import GEOMETRY, blend_scores, prior_data
from v4_train import cutoff, image_scores, make_estimator
from v3_training import measures, sha

ROOT = Path(__file__).resolve().parent


def main():
    source = ROOT/'results/v4_model'
    lock = json.loads((source/'selection_lock.json').read_text(encoding='utf8'))
    datasets = []
    for name in ('train','val','external'):
        path = source/f'{name}_features.npz'
        assert sha(path) == lock['inputs'][name]
        with np.load(path) as cache:
            datasets.append({k:cache[k] for k in cache.files})
    train, val, external = datasets
    records = [json.loads(line) for line in (ROOT/'results/optimization_v2/val_detections.jsonl').read_text(encoding='utf8').splitlines()]
    assert [r['file'] for r in records] == list(val['files'])
    assert sha(ROOT/'weights/relation_v2.joblib') == lock['front_end']['relation_v2.joblib']
    prior = prior_data(records, np.split(val['box'], np.cumsum(val['count'])[:-1]))
    target = ROOT/'outputs/偵測驗證'
    target.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix='validation-', dir=target))
    policy = joblib.load(ROOT/'weights/v4_policy.joblib')
    base = policy['tree'].predict_proba(val['X'][:,:GEOMETRY])[:,1]
    scores = image_scores(blend_scores(base,prior,'linear',.5),val['idx'],len(val['truth']))
    thresholds = []
    for budget in (.01,.015,.02,.025,.03,.04,.05,.075,.10):
        threshold = cutoff(scores,val['truth'],budget)
        thresholds.append(dict(budget=budget,threshold=threshold,**measures(val['truth'],scores>=threshold)))
    trials = []
    x = np.vstack([train['X'][:,:GEOMETRY],external['X'][:,:GEOMETRY]])
    y = np.r_[train['y'],external['y']]
    for leaf in (1,3,4,8):
        model = make_estimator('tree',leaf,GEOMETRY)
        model.fit(x,y)
        base = model.predict_proba(val['X'][:,:GEOMETRY])[:,1]
        for beta in (.25,.5,.75):
            scores = image_scores(blend_scores(base,prior,'linear',beta),val['idx'],len(val['truth']))
            threshold = cutoff(scores,val['truth'],.02)
            trials.append(dict(leaf=leaf,prior_weight=beta,threshold=threshold,**measures(val['truth'],scores>=threshold)))
    for name, rows in [('偵測門檻驗證.csv',thresholds),('新增模型驗證.csv',trials)]:
        with (output/name).open('w',encoding='utf-8-sig',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print('已寫入驗證結果', output)


if __name__ == '__main__':
    main()
