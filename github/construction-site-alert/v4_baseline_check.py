"""Replay V1/V2 on the same JPEGs with a per-frame cache of identical YOLO calls."""
import csv
import json
from pathlib import Path
import time
import cv2
import numpy as np
from ultralytics import YOLO
from v3_pipeline import inspect_frame,read_policy

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/v4_baseline_check'

class FrameCache:
    def __init__(self,path):
        self.model=YOLO(str(path))
        self.cache={}
    def predict(self,frame,**kwargs):
        key=json.dumps(kwargs,sort_keys=True)
        if key not in self.cache:self.cache[key]=self.model.predict(frame,**kwargs)
        return self.cache[key]

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    detector=FrameCache(ROOT/'weights/best.pt')
    people=FrameCache(ROOT/'weights/yolo11n.pt')
    policies={k:read_policy(k) for k in ('V1 基準版','V2 降誤報版')}
    with (ROOT/'results/split_manifest.csv').open(encoding='utf-8-sig') as src:
        tests=[r for r in csv.DictReader(src) if r['split']=='test']
    with (ROOT/'results/optimization_v2/conservative/test_predictions.csv').open(encoding='utf-8-sig') as src:
        historical={r['file']:r for r in csv.DictReader(src)}
    assert len(tests)==len(historical)==3001
    tick=time.perf_counter()
    results=[]
    for i,row in enumerate(tests):
        filename=row['name']+'.jpg'
        frame=cv2.imdecode(np.fromfile(ROOT/'data/yolo/images/test'/filename,np.uint8),cv2.IMREAD_COLOR)
        detector.cache.clear();people.cache.clear()
        rec={'file':filename,'truth':int(row['risk'])}
        for key,policy in policies.items():
            _,ev,_=inspect_frame(frame,detector,people,policy,{'mode':'off'})
            rec[key[:2]]=int(bool(ev))
        rec['archived_V1']=int(historical[filename]['baseline'])
        rec['archived_V2']=int(historical[filename]['optimized'])
        results.append(rec)
        if (i+1)%750==0: print('Baseline replay',i+1,flush=True)
    with (OUT/'runtime_3001.csv').open('w',encoding='utf-8-sig',newline='') as dst:
        w=csv.DictWriter(dst,fieldnames=list(results[0]))
        w.writeheader();w.writerows(results)
    report=dict(images=len(results),scope='same V3 demo inspect_frame entry point; independently executed V1 and V2 decisions, identical YOLO calls reused only within each image',seconds=round(time.perf_counter()-tick,2))
    for key in ('V1','V2'):
        report[key]={k:sum(r['truth']==int(k in ('TP','FN')) and r[key]==int(k in ('TP','FP')) for r in results) for k in ('TP','FP','FN','TN')}
        report[key]['agreement_with_archive']=sum(r[key]==r['archived_'+key] for r in results)
    (OUT/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print('Completed paired baseline replay.',flush=True)

if __name__=='__main__':run()
