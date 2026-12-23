from pathlib import Path
import json,csv
import numpy as np
from sklearn.metrics import accuracy_score,balanced_accuracy_score,precision_recall_fscore_support,confusion_matrix
from ultralytics import YOLO
import cv2
from engine import analyze
ROOT=Path(__file__).resolve().parent
def infer(model,split):
    rows=[]
    files=sorted((ROOT/'data/yolo/images'/split).glob('*.jpg'))
    for i,r in enumerate(model.predict(source=str(ROOT/'data/yolo/images'/split),stream=True,imgsz=512,rect=False,conf=.01,verbose=False,batch=8)):
        p=Path(r.path);labs=(ROOT/'data/yolo/labels'/split/(p.stem+'.txt')).read_text().splitlines();truth=any(x.startswith('1 ') for x in labs)
        probs=[float(b.conf[0]) for b in r.boxes if int(b.cls[0])==1]
        rows.append({'file':p.name,'truth':int(truth),'risk_score':max(probs,default=0)})
    return rows
def metrics(rows,t):
    y=[r['truth'] for r in rows];pr=[int(r['risk_score']>=t) for r in rows]
    p,r,f,_=precision_recall_fscore_support(y,pr,average='binary',zero_division=0)
    return {'threshold':float(t),'images':len(rows),'positive_images':sum(y),'accuracy':float(accuracy_score(y,pr)),'balanced_accuracy':float(balanced_accuracy_score(y,pr)),'precision':float(p),'recall':float(r),'f1':float(f),'confusion_matrix_TN_FP_FN_TP':confusion_matrix(y,pr,labels=[0,1]).tolist()}
def main():
    model=YOLO(str(ROOT/'weights/best.pt'));val=infer(model,'val')
    trials=[metrics(val,t) for t in sorted(set([.25]+list(np.arange(.02,.61,.02))))];best=max(trials,key=lambda x:(x['f1'],x['recall']));t=best['threshold']
    (ROOT/'results/threshold_tuning.json').write_text(json.dumps(trials,indent=2))
    rows=infer(model,'test');m=metrics(rows,t);m['validation_selection']=best;m['validation_baseline_threshold_025']=metrics(val,.25)
    m['always_no_alarm_accuracy']=1-m['positive_images']/m['images']
    import torch
    det=model.val(data=str(ROOT/'data/yolo/data.yaml'),split='test',imgsz=512,batch=8,workers=0,device=0 if torch.cuda.is_available() else 'cpu',project=str(ROOT/'results'),name='test_detection',exist_ok=True)
    m['detection_mAP50']=float(det.box.map50);m['detection_mAP50_95']=float(det.box.map)
    m['AP50_by_class']={model.names[int(k)]:float(v) for k,v in zip(det.box.ap_class_index,det.box.ap50)}
    (ROOT/'results/final_metrics.json').write_text(json.dumps(m,indent=2))
    with (ROOT/'results/test_predictions.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    # Evidence samples show both success and failure, chosen by immutable filename order.
    groups={'TP':[],'TN':[],'FP':[],'FN':[]}
    for r in rows:
        pred=r['risk_score']>=t;key=('T' if pred==bool(r['truth']) else 'F')+('P' if pred else 'N');groups[key].append(r)
    ev=[]
    for key,items in groups.items():
        for row in items[:2]:
            p=ROOT/'data/yolo/images/test'/row['file'];im=cv2.imdecode(np.fromfile(p,dtype=np.uint8),1)
            out,events=analyze(im,model,None,conf=t,policy='baseline')
            dest=ROOT/'outputs/examples'/f'{key}_{p.stem}.jpg';cv2.imencode('.jpg',out)[1].tofile(dest)
            ev.append({'category':key,**row,'output':dest.name})
    (ROOT/'outputs/examples/index.json').write_text(json.dumps(ev,indent=2));print(json.dumps(m,indent=2),flush=True)
if __name__=='__main__':main()
