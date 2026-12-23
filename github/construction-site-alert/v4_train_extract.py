"""Read train/validation originals and reproduce the V4 feature cache."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
from v4_model import ROOT, HI_SIZE, detections
from v3_training import load_split

OUT=ROOT/'results/v4_model'
OUT.mkdir(exist_ok=True,parents=True)


def image(path):
    img=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
    if img is None:raise ValueError(path)
    return img


def detect_split(split):
    if split not in ('train','val'):raise ValueError('development splits only')
    records=load_split(split)
    path=OUT/(split+'_high.jsonl')
    existing={}
    if path.exists():
        for line in path.read_text(encoding='utf8').splitlines():
            row=json.loads(line)
            existing[row['file']]=row
    remaining=[r for r in records if r['file'] not in existing]
    model=YOLO(str(ROOT/'weights/best.pt'))
    with path.open('a',encoding='utf8') as target,ThreadPoolExecutor(4) as pool:
        for i in range(0,len(remaining),8):
            rows=remaining[i:i+8]
            frames=list(pool.map(image,[ROOT/'data/yolo/images'/split/r['file'] for r in rows]))
            preds=model.predict(frames,imgsz=HI_SIZE,rect=False,conf=.01,max_det=100,verbose=False)
            for row,pred in zip(rows,preds):
                m,r=detections(pred)
                target.write(json.dumps({'file':row['file'],'high_machines':m,'high_risks':r})+'\n')
            target.flush()
            if i%400==0:print(split,'high',i+len(existing),len(records),flush=True)
    print(split,'complete',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('splits',nargs='+',choices=['train','val'])
    args=parser.parse_args()
    for split in args.splits:detect_split(split)
