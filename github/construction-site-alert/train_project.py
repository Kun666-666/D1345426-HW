"""Reproducible baseline + tuned detector; validation selects all settings."""
from pathlib import Path
import argparse,csv,json,shutil,random,time
import numpy as np
import yaml
from ultralytics import YOLO
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=12);p.add_argument('--device',default='0');p.add_argument('--imgsz',type=int,default=512);p.add_argument('--max-negatives',type=int,default=1200);a=p.parse_args()
    data=ROOT/'data/yolo/data.yaml'; runs=ROOT/'results/runs'; rows=[]
    config=yaml.safe_load(data.read_text(encoding='utf-8'))
    paths=sorted((ROOT/'data/yolo/images/train').glob('*.jpg'))
    positives=[p for p in paths if any(x.startswith('1 ') for x in (ROOT/'data/yolo/labels/train'/(p.stem+'.txt')).read_text().splitlines())]
    negatives=[p for p in paths if p not in positives];random.Random(42).shuffle(negatives)
    paths=sorted(positives+negatives[:a.max_negatives]) if a.max_negatives>0 else paths
    standard=ROOT/'data/yolo/standard_train.txt';standard.write_text('\n'.join(str(p) for p in paths),encoding='utf-8')
    base_config=dict(config);base_config['train']=str(standard);base_data=ROOT/'data/yolo/standard.yaml';base_data.write_text(yaml.safe_dump(base_config),encoding='utf-8')
    (ROOT/'results/training_subset.json').write_text(json.dumps({'seed':42,'unique_images':len(paths),'risk_images':len(positives),'files':[p.name for p in paths]},indent=2))
    listing=ROOT/'data/yolo/balanced_train.txt';listing.write_text('\n'.join(str(p) for p in paths+positives*7),encoding='utf-8')
    config['train']=str(listing);balanced=ROOT/'data/yolo/balanced.yaml';balanced.write_text(yaml.safe_dump(config),encoding='utf-8')
    # T1 changes only freeze. T2 changes only positive training repetition vs T1.
    for tag,freeze,repeat in [('T0_frozen',10,1),('T1_finetune',0,1),('T2_balanced',0,8)]:
        model=YOLO(str(ROOT/'weights/yolo11n.pt'))
        model.train(data=str(balanced if repeat>1 else base_data),epochs=a.epochs,imgsz=a.imgsz,batch=8,device=a.device,workers=0,optimizer='AdamW',lr0=.001,lrf=.01,freeze=freeze,seed=42,deterministic=True,patience=8,project=str(runs),name=tag,exist_ok=True,plots=True,close_mosaic=3,cache=False,amp=True)
        best=YOLO(str(runs/tag/'weights/best.pt'));m=best.val(data=str(data),split='val',imgsz=a.imgsz,batch=8,device=a.device,workers=0,plots=False)
        ap=dict(zip(map(int,m.box.ap_class_index),map(float,m.box.ap50)))
        rows.append(dict(run=tag,freeze=freeze,positive_repeat=repeat,lr0=.001,epochs=a.epochs,imgsz=a.imgsz,val_mAP50=float(m.box.map50),val_mAP50_95=float(m.box.map),val_risk_AP50=ap.get(1,0)))
        with (ROOT/'results/tuning.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    selected=max(rows,key=lambda x:(x['val_risk_AP50'],x['val_mAP50']))
    shutil.copy2(runs/selected['run']/'weights/best.pt',ROOT/'weights/best.pt')
    (ROOT/'results/selection.json').write_text(json.dumps(selected,indent=2),encoding='utf-8')
    print('SELECTED',selected,flush=True)
if __name__=='__main__': main()
