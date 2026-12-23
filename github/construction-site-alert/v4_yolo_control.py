"""Paired validation-only detector experiment. Match the training schedule and label counts."""
from pathlib import Path
import csv
import json
import random
import shutil
import time
import hashlib

import cv2
import numpy as np
import yaml
from PIL import Image
from ultralytics import YOLO

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/v4_yolo_control'
DATA=ROOT/'data/v4_yolo_control'
SEED=521
ARMS=('repeat_originals','external_photographs')
THRESHOLDS=(.05,.10,.15,.20,.30,.40,.50,.60,.70,.80)

def json_lines(path):
    return [json.loads(s) for s in path.read_text(encoding='utf8').splitlines() if s.strip()]

def write_table(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def stage_image(split,name,source,lines,normalized=None):
    folder=DATA/'images'/split
    folder.mkdir(parents=True,exist_ok=True)
    labels=DATA/'labels'/split
    labels.mkdir(parents=True,exist_ok=True)
    dest=folder/name
    if not dest.exists():
        if normalized is None:shutil.copy2(source,dest)
        else:dest.write_bytes(normalized)
    (labels/(dest.stem+'.txt')).write_text('\n'.join(lines),encoding='ascii')
    return dest

def stage_original(record,split):
    name=record['file']
    label=ROOT/'data/yolo/labels'/split/(Path(name).stem+'.txt')
    lines=['0 '+s.split(maxsplit=1)[1] for s in label.read_text().splitlines() if s.startswith('1 ')]
    return stage_image(split,name,ROOT/'data/yolo/images'/split/name,lines)

def stage_external(row):
    file=ROOT/row['file']
    w,h=Image.open(file).size
    lines=[]
    for box in row['boxes']:
        values=np.asarray(box,dtype=float)
        if row.get('box_format')!='normalized_xyxy':values/=np.array([w,h,w,h])
        x1,y1,x2,y2=np.clip(values,0,1)
        assert x1<x2 and y1<y2
        lines.append('0 '+' '.join(f'{v:.7f}' for v in [(x2+x1)/2,(y2+y1)/2,x2-x1,y2-y1]))
    assert bool(lines)==bool(row['truth'])
    data=file.read_bytes()
    normalized=None
    stem='field_'+hashlib.sha256(data).hexdigest()[:16]
    if not data.endswith(b'\xff\xd9'):
        frame=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
        assert frame is not None and frame.shape[:2]==(h,w)
        normalized=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,97])[1].tobytes()
        stem+='_normalized'
    return stage_image('train',stem+'.jpg',file,lines,normalized)

def config():
    OUT.mkdir(parents=True,exist_ok=True)
    manifests=[ROOT/'data/v4_field/train.jsonl',ROOT/'data/v4_external/sourcing_train.jsonl']
    external=[r for p in manifests for r in json_lines(p)]
    frozen=OUT/'external_snapshot.json'
    if frozen.exists():external=json.loads(frozen.read_text(encoding='utf8'))
    else:frozen.write_text(json.dumps(external,ensure_ascii=False,indent=2),encoding='utf8')
    rng=random.Random(SEED)
    records=json_lines(ROOT/'results/optimization_v2/train_detections.jsonl')
    pos=[r for r in records if r['truth']]
    neg=[r for r in records if not r['truth']]
    hard=[r for r in neg if r['people'] and r['machines']]
    selected=rng.sample(hard,110)
    taken={r['file'] for r in selected}
    selected+=rng.sample([r for r in neg if r['file'] not in taken],32)
    base_pos=[stage_original(r,'train') for r in pos]
    base_neg=[stage_original(r,'train') for r in selected]
    ext=[stage_external(r) for r in external]
    control=[rng.choice(base_pos if r['truth'] else base_neg) for r in external]
    val=json_lines(ROOT/'results/optimization_v2/val_detections.jsonl')
    vpos=[r for r in val if r['truth']]
    vneg=rng.sample([r for r in val if not r['truth']],100)
    vpaths=[stage_original(r,'val') for r in vpos+vneg]
    (DATA/'val.txt').write_text('\n'.join(map(str,vpaths)),encoding='utf8')
    for arm,extra in zip(ARMS,[control,ext]):
        listing=base_pos*3+base_neg+extra*3
        (DATA/(arm+'.txt')).write_text('\n'.join(map(str,listing)),encoding='utf8')
        cfg=dict(path=str(DATA),train=str(DATA/(arm+'.txt')),val=str(DATA/'val.txt'),names={0:'exposed_worker'})
        (DATA/(arm+'.yaml')).write_text(yaml.safe_dump(cfg,allow_unicode=True),encoding='utf8')
    return external

def run():
    external=config()
    common=dict(epochs=4,batch=2,imgsz=512,device=0,workers=0,optimizer='AdamW',lr0=.0005,lrf=.2,
                freeze=10,patience=0,seed=SEED,deterministic=True,amp=False,mosaic=.25,close_mosaic=1,
                fliplr=.5,plots=False,cache=False,verbose=False,project=str(OUT/'fits'),exist_ok=True)
    protocol={'purpose':'validation-only matched-data ablation, does not set the shipped policy or access test images',
              'common':common,'epochs':4,'source':'same T2 backbone, new single-class head; risk boxes only',
              'external_images':len(external),'external_positive':sum(r['truth'] for r in external),
              'base_original_positive':37,'base_hard_negative':110,'base_random_negative':32,
              'thresholds':THRESHOLDS,'locked_evaluation':'evaluate the last epoch of each arm on the full 1452 validation images at all listed thresholds'}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf8')
    val=json_lines(ROOT/'results/optimization_v2/val_detections.jsonl')
    import sys
    only_external='--repeat-external' in sys.argv
    summary=[]
    if only_external:
        with (OUT/'validation_trials.csv').open(encoding='utf-8-sig') as old:
            summary=[r for r in csv.DictReader(old) if r['arm']==ARMS[0]]
    for arm in (ARMS[1:] if only_external else ARMS):
        model=YOLO(str(ROOT/'weights/best.pt'))
        tick=time.perf_counter()
        model.train(data=str(DATA/(arm+'.yaml')),name=arm,**common)
        ckpt=OUT/'fits'/arm/'weights/last.pt'
        detector=YOLO(str(ckpt))
        predictions=[]
        for start in range(0,len(val),4):
            rows=val[start:start+4]
            images=[cv2.imdecode(np.fromfile(ROOT/'data/yolo/images/val'/r['file'],np.uint8),cv2.IMREAD_COLOR) for r in rows]
            preds=detector.predict(images,imgsz=512,device=0,rect=False,conf=.048,verbose=False)
            predictions.extend({'file':r['file'],'truth':r['truth'],'score':float(p.boxes.conf.max()) if len(p.boxes) else 0.} for r,p in zip(rows,preds))
        write_table(arm+'_validation_scores.csv',predictions)
        for t in THRESHOLDS:
            tp=sum(r['truth'] and r['score']>=t for r in predictions)
            fp=sum(not r['truth'] and r['score']>=t for r in predictions)
            fn=sum(r['truth'] and r['score']<t for r in predictions)
            tn=len(val)-tp-fp-fn
            summary.append(dict(arm=arm,threshold=t,TP=tp,FP=fp,FN=fn,TN=tn,F1=2*tp/max(1,2*tp+fp+fn)))
        write_table('validation_trials.csv',summary)
        print('Completed',arm,round(time.perf_counter()-tick,1),'seconds',flush=True)

if __name__=='__main__':run()
