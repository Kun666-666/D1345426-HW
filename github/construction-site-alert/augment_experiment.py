"""Rebuild actual training-image variants and compare frozen-front-end V4 heads.

All variants remain in train. Validation calibrates thresholds; the historical test
is read only after the comparison policies and weights have been locked.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/augmentation_experiment'
DATA = ROOT / 'data/augmentation_experiment'
SEED = 20261203
VARIANTS = ('horizontal_flip', 'dark_080', 'bright_120', 'contrast_080', 'blur_3x3')
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.yolo'))


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def status(stage, **details):
    save_json(OUT / 'status.json', {'stage': stage, 'utc': datetime.now(timezone.utc).isoformat(), **details})
    print(stage, details, flush=True)


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def json_lines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def transform_boxes(boxes, variant):
    if variant == 'horizontal_flip':
        return [[1-x2, y1, 1-x1, y2] for x1, y1, x2, y2 in boxes]
    return [list(box) for box in boxes]


def transform_image(frame, variant):
    import cv2
    import numpy as np
    if variant == 'horizontal_flip':
        return cv2.flip(frame, 1)
    if variant == 'dark_080':
        return np.clip(frame.astype(np.float32) * .8, 0, 255).astype(np.uint8)
    if variant == 'bright_120':
        return np.clip(frame.astype(np.float32) * 1.2, 0, 255).astype(np.uint8)
    if variant == 'contrast_080':
        return np.clip((frame.astype(np.float32)-127.5)*.8+127.5, 0, 255).astype(np.uint8)
    if variant == 'blur_3x3':
        return cv2.GaussianBlur(frame, (3, 3), .6)
    raise ValueError(f'Unknown variant {variant}')


def prepare(raw):
    import cv2
    import numpy as np
    import pyarrow.parquet as pq
    from PIL import Image, ImageDraw
    from relation_features import candidates
    original = json_lines(ROOT / 'results/optimization_v2/train_detections.jsonl')
    positives = [r for r in original if r['truth']]
    negatives = sorted([r for r in original if not r['truth'] and candidates(r, .35)], key=lambda r:r['file'])
    chosen_negatives = random.Random(SEED).sample(negatives, len(positives))
    selected = sorted(positives + chosen_negatives, key=lambda r:r['file'])
    assert len(positives) == 37 and len(selected) == 74
    manifest = read_rows(ROOT / 'results/split_manifest.csv')
    wanted = {r['file'] for r in selected}
    source_map = {(r['source'], r['image_id']):r for r in manifest if r['name']+'.jpg' in wanted}
    assert len(source_map) == 74 and all(r['split']=='train' for r in source_map.values())
    val_test = {r['name']+'.jpg' for r in manifest if r['split']!='train'}
    assert wanted.isdisjoint(val_test)
    protocol = {'seed':SEED, 'source_train_images':74, 'source_risk_images':37,
                'source_control_images':37, 'variants':list(VARIANTS), 'new_images':370,
                'negative_sampling':'fixed-seed sample of train negatives with person/machine candidates',
                'source_groups':'all variants inherit original train source ID; validation and test unchanged',
                'fixed_head':{'trees':220,'min_leaf':2,'V2_weight':.5,'validation_negative_FPR_budget':.02},
                'arms':['original_with_external','repeat_control','image_augmentation'],
                'test_scope':'historical regression only, model branch, no manual zone or distance alarms',
                'external_training':'retain the original 17-source cached external features without new variants',
                'dataset_manifest_sha256':sha(ROOT/'results/split_manifest.csv')}
    locked = OUT/'protocol.json'
    if locked.exists() and json.loads(locked.read_text(encoding='utf-8')) != protocol:
        raise ValueError('Existing augmentation experiment uses a different protocol')
    save_json(locked, protocol)
    records=[]
    for filename in sorted({name for name,_ in source_map}):
        status('preparing', source=filename)
        for batch in pq.ParquetFile(raw/filename).iter_batches(batch_size=16, columns=['image','image_id','excavator','rule_4_violation']):
            for row in batch.to_pylist():
                locked_row=source_map.get((filename,str(row['image_id'])))
                if locked_row is None:continue
                payload=row['image']['bytes']
                assert hashlib.sha256(payload).hexdigest()==locked_row['sha256']
                stem=locked_row['name']
                im=Image.open(io.BytesIO(payload)).convert('RGB')
                original_file=DATA/'originals'/f'{stem}.jpg'
                original_file.parent.mkdir(parents=True,exist_ok=True)
                im.save(original_file,quality=93)
                frame=cv2.imdecode(np.fromfile(original_file,np.uint8),cv2.IMREAD_COLOR)
                risk=(row.get('rule_4_violation') or {}).get('bounding_box') or []
                machine=row.get('excavator') or []
                machine=[b for b in machine if b[2]>b[0] and b[3]>b[1]]
                for variant in ('original',*VARIANTS):
                    image_file=original_file if variant=='original' else DATA/'images/train'/f'{stem}__{variant}.png'
                    if variant!='original':
                        image_file.parent.mkdir(parents=True,exist_ok=True)
                        ok,encoded=cv2.imencode('.png',transform_image(frame,variant))
                        assert ok
                        encoded.tofile(image_file)
                    risk_boxes=transform_boxes(risk,variant)
                    machine_boxes=transform_boxes(machine,variant)
                    labels=[]
                    for cls,boxes in [(0,machine_boxes),(1,risk_boxes)]:
                        for x1,y1,x2,y2 in boxes:
                            assert 0<=x1<x2<=1 and 0<=y1<y2<=1
                            labels.append(f'{cls} {(x1+x2)/2:.9f} {(y1+y2)/2:.9f} {x2-x1:.9f} {y2-y1:.9f}')
                    label_file=DATA/'labels/train'/f'{image_file.stem}.txt'
                    label_file.parent.mkdir(parents=True,exist_ok=True)
                    label_file.write_text('\n'.join(labels),encoding='utf-8')
                    records.append({'source':stem+'.jpg','split':'train','group':stem+'.jpg','variant':variant,
                                    'truth':int(bool(risk)), 'image':str(image_file.relative_to(ROOT)),
                                    'label':str(label_file.relative_to(ROOT)), 'risk_boxes':risk_boxes,
                                    'excavator_boxes':machine_boxes,'width':im.width,'height':im.height,
                                    'image_sha256':sha(image_file),'source_raw_sha256':locked_row['sha256']})
    assert len(records)==444 and len({r['source'] for r in records})==74
    assert len([r for r in records if r['truth'] and r['variant']!='original'])==185
    records.sort(key=lambda r:(r['source'],r['variant']))
    with (OUT/'manifest.jsonl').open('w',encoding='utf-8') as stream:
        for r in records:stream.write(json.dumps(r,ensure_ascii=False)+'\n')
    # Preview one source across all variants, with the actual transformed ground truth.
    example=next(r['source'] for r in records if r['truth'])
    sheet=Image.new('RGB',(1440,780),'white');draw=ImageDraw.Draw(sheet)
    for i,variant in enumerate(('original',*VARIANTS)):
        r=next(r for r in records if r['source']==example and r['variant']==variant)
        image=Image.open(ROOT/r['image']).convert('RGB')
        pen=ImageDraw.Draw(image)
        for boxes,color in [(r['excavator_boxes'],'cyan'),(r['risk_boxes'],'red')]:
            for x1,y1,x2,y2 in boxes:pen.rectangle((x1*image.width,y1*image.height,x2*image.width,y2*image.height),outline=color,width=4)
        image.thumbnail((470,350));x=(i%3)*480;y=(i//3)*390
        sheet.paste(image,(x+(470-image.width)//2,y+30));draw.text((x+10,y+8),variant,fill='black')
    sheet.save(OUT/'augmentation_preview.jpg',quality=95)
    save_json(OUT/'data_audit.json',{'source_images':74,'source_risk_images':37,'source_negative_images':37,
              'new_images':370,'new_risk_images':185,'new_negative_images':185,
              'total_original_and_variant_images':444,'validation_images_changed':0,'test_images_changed':0})
    return records


def extract():
    import numpy as np
    from ultralytics import YOLO
    from v4_model import raw_frame,proposals,iou
    from v4_train_extract import image
    import torch,sklearn,ultralytics,cv2
    save_json(OUT/'environment.json',{'python':platform.python_version(),'torch':torch.__version__,
             'sklearn':sklearn.__version__,'ultralytics':ultralytics.__version__,'numpy':np.__version__,
             'opencv':cv2.__version__,'cuda':torch.cuda.is_available(),
             'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})
    model=YOLO(str(ROOT/'weights/best.pt'));people=YOLO(str(ROOT/'weights/yolo11n.pt'))
    manifest=json_lines(OUT/'manifest.jsonl')
    cache=OUT/'detections.jsonl'
    existing={r['image_sha256']:r for r in json_lines(cache)} if cache.exists() else {}
    with cache.open('a',encoding='utf-8') as stream:
        for i,row in enumerate(manifest):
            if row['image_sha256'] in existing:continue
            frame=image(ROOT/row['image']);rec=raw_frame(frame,model,people)
            rec.update(file=row['image'],source=row['source'],variant=row['variant'],truth=row['truth'],
                       image_sha256=row['image_sha256'],gt_risk=(np.array(row['risk_boxes']).reshape(-1,4)*[rec['w'],rec['h'],rec['w'],rec['h']]).tolist())
            stream.write(json.dumps(rec)+'\n');stream.flush()
            if (i+1)%20==0:status('extracting',completed=i+1,total=len(manifest))
    records=json_lines(cache)
    by_hash={r['image_sha256']:r for r in records}
    assert len(by_hash)==444
    records=[by_hash[r['image_sha256']] for r in manifest]
    for name,chosen in [('original_subset',[r for r in records if r['variant']=='original']),
                        ('augmented',[r for r in records if r['variant']!='original'])]:
        xs=[];ys=[];groups=[];sources=[]
        for rec in chosen:
            for p,m,vec in proposals(rec):
                xs.append(vec);ys.append(int(any(iou(p,g)>=.15 for g in rec['gt_risk'])))
                groups.append(rec['source']);sources.append(rec['file'])
        np.savez_compressed(OUT/(name+'_features.npz'),X=np.asarray(xs,dtype=np.float32),y=ys,groups=groups,sources=sources)
    return records


def train():
    import joblib
    import numpy as np
    from v4_train import make_estimator,cutoff,image_scores
    from v4_model import prior_data,blend_scores,GEOMETRY
    from v3_training import measures
    from threadpoolctl import threadpool_limits
    cache=ROOT/'results/v4_model'
    train,val,ext=[np.load(cache/(s+'_features.npz'),allow_pickle=False) for s in ['train','val','external']]
    assert len(train['files'])==5426 and len(val['files'])==1452
    assert train['truth'].sum()==37 and val['truth'].sum()==8
    assert set(train['files']).isdisjoint(val['files'])
    lock=json.loads((cache/'selection_lock.json').read_text(encoding='utf-8'))
    assert sha(ROOT/'weights/v4_policy.joblib')==lock['weights_sha256']
    assert sha(ROOT/'weights/relation_v2.joblib')==lock['front_end']['relation_v2.joblib']
    for key,data in [('train',train),('val',val),('external',ext)]:
        assert sha(cache/(key+'_features.npz'))==lock['inputs'][key]
    val_records=json_lines(ROOT/'results/optimization_v2/val_detections.jsonl')
    assert [r['file'] for r in val_records]==val['files'].tolist()
    boxes=np.split(val['box'],np.cumsum(val['count'])[:-1])
    prior=prior_data(val_records,boxes)
    subsets={n:np.load(OUT/(n+'_features.npz'),allow_pickle=False) for n in ['original_subset','augmented']}
    assert set(subsets['augmented']['groups']).issubset(set(train['files']))
    assert set(subsets['augmented']['groups']).isdisjoint(set(val['files']))
    x0=np.vstack([train['X'][:,:GEOMETRY],ext['X'][:,:GEOMETRY]])
    y0=np.r_[train['y'],ext['y']]
    controls={
        'original_with_external':(x0,y0),
        'repeat_control':(np.vstack([x0,*[subsets['original_subset']['X']]*5]),np.r_[y0,np.tile(subsets['original_subset']['y'],5)]),
        'image_augmentation':(np.vstack([x0,subsets['augmented']['X']]),np.r_[y0,subsets['augmented']['y']])}
    comparisons=[]
    for name,(x,y) in controls.items():
        status('training',arm=name,pairs=len(y),positive_pairs=int(sum(y)))
        with threadpool_limits(limits=3):
            tree=make_estimator('tree',2,GEOMETRY);tree.fit(x,y);tree.n_jobs=1
        scores=blend_scores(tree.predict_proba(val['X'][:,:GEOMETRY])[:,1],prior,'linear',.5)
        scores=image_scores(scores,val['idx'],len(val['truth']))
        threshold=cutoff(scores,val['truth'],.02)
        metrics=measures(val['truth'],scores>=threshold)
        policy=dict(kind='v4',tree=tree,visual_weight=0,late_fusion='linear',prior_weight=.5,
                    protected=False,threshold=threshold,config={'risk_conf':.01,'margin':.15},
                    selection={'experiment':'augmentation','arm':name,'validation':metrics})
        path=OUT/(name+'.joblib');joblib.dump(policy,path,compress=3)
        comparisons.append({'arm':name,'train_pairs':len(y),'positive_pairs':int(sum(y)),
                            'threshold':threshold,**metrics,'weights_sha256':sha(path)})
        with (OUT/(name+'_validation.csv')).open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(['file','truth','score','prediction'])
            writer.writerows(zip(val['files'],val['truth'],scores,(scores>=threshold).astype(int)))
    ref=comparisons[0]
    reproduce=all(ref[k]==int(lock['selected']['val_'+k]) for k in ['TP','FP','FN','TN'])
    save_json(OUT/'validation_comparison.json',{'scope':'unchanged 1452-image validation, 8 risk images',
              'reproduces_v4_counts':reproduce,'arms':comparisons})
    selected=max(comparisons,key=lambda r:(r['recall'],-r['FP'],r['f1'],r['arm']=='original_with_external'))
    save_json(OUT/'selection_lock.json',{'locked_utc':datetime.now(timezone.utc).isoformat(),
              'selected_by_validation':selected['arm'],'arms':comparisons,
              'test_not_read_by_training':True,'protocol_sha256':sha(OUT/'protocol.json'),
              'deployment':'Original V4 remains the default; augmentation is an optional experimental policy.'})
    # Add an optional model without changing the original package default.
    import shutil
    shutil.copy2(OUT/'image_augmentation.joblib',ROOT/'weights/v4_augmentation.joblib')
    return comparisons


def recover_test(raw):
    import pyarrow.parquet as pq
    from PIL import Image
    manifest=[r for r in read_rows(ROOT/'results/split_manifest.csv') if r['split']=='test']
    requests={r['image_id']:r for r in manifest}
    previous=read_rows(ROOT/'results/v4_model/runtime_3001.csv')
    expected={r['file']:r['input_sha256'] for r in previous}
    found=[]
    for batch in pq.ParquetFile(raw/'test.parquet').iter_batches(batch_size=16,columns=['image','image_id']):
        for row in batch.to_pylist():
            r=requests.get(str(row['image_id']))
            if r is None:continue
            b=row['image']['bytes'];assert hashlib.sha256(b).hexdigest()==r['sha256']
            target=DATA/'historical_test'/f"{r['name']}.jpg"
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():Image.open(io.BytesIO(b)).convert('RGB').save(target,quality=93)
            found.append({'file':target.name,'path':str(target.relative_to(ROOT)),
                          'sha256':sha(target),'matches_archived_jpeg':sha(target)==expected[target.name]})
    assert len(found)==3001 and len({r['file'] for r in found})==3001
    save_json(OUT/'test_image_provenance.json',{'images':3001,'matches_archived_jpeg':sum(r['matches_archived_jpeg'] for r in found),
              'rows':sorted(found,key=lambda r:r['file'])})
    return found


def evaluate(raw):
    import joblib
    import numpy as np
    from ultralytics import YOLO
    from v4_model import raw_frame,proposals,prior_data,head_scores,blend_scores
    from v3_training import measures
    from v4_train_extract import image
    lock=json.loads((OUT/'selection_lock.json').read_text(encoding='utf-8'))
    policies={'shipped_v4':joblib.load(ROOT/'weights/v4_policy.joblib')}
    for r in lock['arms']:
        path=OUT/(r['arm']+'.joblib');assert sha(path)==r['weights_sha256']
        policies[r['arm']]=joblib.load(path)
    fingerprint={'policies':{'shipped_v4':sha(ROOT/'weights/v4_policy.joblib'),
                 **{r['arm']:r['weights_sha256'] for r in lock['arms']}},
                 'detectors':{name:sha(ROOT/'weights'/name) for name in ['best.pt','yolo11n.pt']},
                 'protocol_sha256':sha(OUT/'protocol.json')}
    replay_lock=OUT/'evaluation_lock.json'
    if replay_lock.exists() and json.loads(replay_lock.read_text(encoding='utf-8'))!=fingerprint:
        raise ValueError('Saved historical predictions use different weights or protocol. Use a fresh experiment directory.')
    save_json(replay_lock,fingerprint)
    files=recover_test(raw)
    truth={r['file']:int(r['truth']) for r in read_rows(ROOT/'results/v4_model/runtime_3001.csv')}
    detector=YOLO(str(ROOT/'weights/best.pt'));people=YOLO(str(ROOT/'weights/yolo11n.pt'))
    path=OUT/'historical_test_predictions.jsonl'
    rows={r['file']:r for r in json_lines(path)} if path.exists() else {}
    with path.open('a',encoding='utf-8') as stream:
        for i,item in enumerate(sorted(files,key=lambda r:r['file'])):
            if item['file'] in rows:continue
            start=time.perf_counter();rec=raw_frame(image(ROOT/item['path']),detector,people)
            pairs=proposals(rec);decisions={};scores={}
            if pairs:
                x=np.stack([p[2] for p in pairs]);prior=prior_data([rec],[[p[0] for p in pairs]])
                for name,policy in policies.items():
                    score=blend_scores(head_scores(x,policy),prior,policy['late_fusion'],policy['prior_weight'])
                    scores[name]=float(max(score));decisions[name]=int(scores[name]>=policy['threshold'])
            else:
                scores={name:-1. for name in policies};decisions={name:0 for name in policies}
            row={'file':item['file'],'truth':truth[item['file']],'decisions':decisions,'scores':scores,
                 'seconds':round(time.perf_counter()-start,4)}
            stream.write(json.dumps(row)+'\n');stream.flush();rows[item['file']]=row
            if (i+1)%100==0:status('evaluating_historical_test',completed=i+1,total=3001)
    assert len(rows)==3001
    reports=[{'arm':name,**measures([r['truth'] for r in rows.values()],
                                   [r['decisions'][name] for r in rows.values()])} for name in policies]
    save_json(OUT/'historical_test_comparison.json',{'scope':'fixed historical regression, model branch only',
              'selected_before_test':lock['selected_by_validation'],'arms':reports,
              'note':'Test results are reported after locking and are not used to change the model or threshold.'})
    status('complete',sources=74,new_training_images=370,validation=str(OUT/'validation_comparison.json'),
           test=str(OUT/'historical_test_comparison.json'))
    return reports


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','extract','train','evaluate','all'])
    parser.add_argument('--raw',type=Path,default=ROOT/'data/raw')
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.stage in ('prepare','evaluate','all') and not (args.raw/'test.parquet').is_file():
        from v4_import_dataset import select_raw
        chosen=select_raw()
        if not chosen:raise ValueError('No raw dataset directory selected')
        args.raw=Path(chosen)
    if args.stage in ('prepare','all'):prepare(args.raw)
    if args.stage in ('extract','all'):extract()
    if args.stage in ('train','all'):train()
    if args.stage in ('evaluate','all'):evaluate(args.raw)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        status('failed',error=str(exc));raise
