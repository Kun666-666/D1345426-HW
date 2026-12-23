"""Refit the V4 relation head on CPU using the original train/validation caches."""
import argparse
from datetime import datetime
import json
from pathlib import Path
from tempfile import mkdtemp

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from v3_training import measures, read_json, sha, write_json, write_table
from v4_model import GEOMETRY, blend_scores, prior_data
from v4_train import SEED, cutoff, image_scores, make_estimator


ROOT = Path(__file__).resolve().parent
FEATURES = ROOT / 'results/v4_model'


def load_features(split, expected_hash):
    path = FEATURES / f'{split}_features.npz'
    if sha(path) != expected_hash:
        raise ValueError(f'{path.name} 與定版清單的 SHA-256 不符。請重新解壓原檔。')
    with np.load(path, allow_pickle=False) as cache:
        # The selected V4 head uses the first 43 columns; other columns are appearance features.
        values = {name: cache[name] for name in ('files','truth','idx','box','count','y')}
        values['X'] = np.ascontiguousarray(cache['X'][:, :GEOMETRY])
    return values


def validation_prior(val):
    source = ROOT / 'results/optimization_v2/val_detections.jsonl'
    with source.open(encoding='utf8') as fh:
        records = [json.loads(line) for line in fh if line.strip()]
    filenames = [row['file'] for row in records]
    if filenames != val['files'].tolist():
        raise ValueError('V2 驗證偵測紀錄與特徵快取的照片順序不同。')
    boxes_by_image = np.split(val['box'], np.cumsum(val['count'])[:-1])
    return prior_data(records, boxes_by_image)


def run(leaf, budget):
    lock = read_json(FEATURES / 'selection_lock.json')
    if sha(ROOT / 'weights/relation_v2.joblib') != lock['front_end']['relation_v2.joblib']:
        raise ValueError('V2 權重與定版清單不相符。')
    train, val, external = [load_features(s, lock['inputs'][s]) for s in ('train', 'val', 'external')]
    prior = validation_prior(val)
    output_parent = ROOT / 'outputs/實作重訓'
    output_parent.mkdir(parents=True, exist_ok=True)
    out = Path(mkdtemp(prefix=datetime.now().strftime('%Y%m%d-%H%M%S-'), dir=output_parent))
    print(f"用 CPU 重新擬合兩組模型，訓練原圖 {len(train['files']):,} 張、驗證 {len(val['files']):,} 張。")
    print(f'本次輸出資料夾：{out}', flush=True)

    results = []
    compared = {r['arm']: r for r in read_json(FEATURES/'matched_validation_ablation.json')['arms']}
    selected = lock['selected']
    is_reference = leaf == selected['min_leaf'] and budget == selected['budget']
    detail = [{'file': str(file), 'truth': int(truth)} for file, truth in zip(val['files'], val['truth'])]
    for arm in ('original_only', 'with_external'):
        x, y = train['X'], train['y']
        if arm == 'with_external':
            x = np.concatenate([x, external['X']])
            y = np.concatenate([y, external['y']])
        tree = make_estimator('tree', leaf, GEOMETRY)
        tree.fit(x, y)
        tree.n_jobs = 1
        combined = blend_scores(tree.predict_proba(val['X'])[:,1], prior, 'linear', 0.5)
        scores = image_scores(combined, val['idx'], len(val['truth']))
        threshold = cutoff(scores, val['truth'], budget)
        prediction = scores >= threshold
        result = dict(arm=arm, seed=SEED, n_estimators=tree.n_estimators, min_leaf=leaf,
                      budget=budget, prior_weight=0.5, train_pairs=len(y), positive_pairs=int(sum(y)),
                      threshold=threshold, **measures(val['truth'], prediction))
        if is_reference:
            reference = compared[arm]
            counts_match = all(result[k] == int(reference['val_'+k]) for k in ('TP','FP','FN','TN'))
            result['matches_reference'] = bool(counts_match and np.isclose(threshold, float(reference['val_threshold']),
                                                                           atol=1e-10, rtol=0))
        for row, score, pred in zip(detail, scores, prediction):
            row[arm+'_score'], row[arm+'_flag'] = float(score), int(pred)
        model = dict(kind='v4', tree=tree, visual_weight=0, late_fusion='linear', prior_weight=0.5,
                     protected=False, threshold=threshold, config={'risk_conf':0.01,'margin':0.15},
                     selection=result)
        joblib.dump(model, out/f'{arm}.joblib', compress=3)
        results.append(result)
        print(f"{arm}: TP={result['TP']} FP={result['FP']} FN={result['FN']} TN={result['TN']}，門檻 {threshold:.8f}", flush=True)
    write_table(out/'驗證比較.csv', results)
    write_table(out/'逐張驗證結果.csv', detail)
    write_json(out/'設定與驗證結果.json', {'evaluation':'validation', 'inputs_sha256':lock['inputs'],
               'source_images':{'train':len(train['files']),'validation':len(val['files']),'external':len(external['files'])},
               'runs':results})
    if is_reference:
        if not all(r['matches_reference'] for r in results):
            raise RuntimeError(f'已保留本次結果於 {out}。與定版紀錄有差異，請檢查套件版本。')
        print('兩組驗證混淆矩陣與門檻均和定版比較紀錄一致。')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--min-leaf', type=int, default=2, help='每個樹葉節點至少包含的訓練樣本數')
    parser.add_argument('--budget', type=float, default=0.02, help='驗證負例中允許的誤報比例')
    args = parser.parse_args()
    if args.min_leaf < 1 or not 0 < args.budget < 1:
        parser.error('--min-leaf 必須至少為 1，--budget 必須介於 0 與 1 之間。')
    with threadpool_limits(limits=3):
        run(args.min_leaf, args.budget)
