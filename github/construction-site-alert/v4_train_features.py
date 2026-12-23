"""Build source-traceable candidate arrays from development images or outside evidence."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
import numpy as np
from ultralytics import YOLO
from v4_model import ROOT, proposals, raw_frame, views, embeddings, iou
from v4_train_extract import OUT, image
from v3_training import load_split


def original(split):
    records=load_split(split)
    high=OUT/(split+'_high.jsonl')
    while True:
        if high.exists():
            try:
                extras={x['file']:x for x in map(json.loads,high.read_text(encoding='utf8').splitlines())}
                if len(extras)==len(records): break
            except json.JSONDecodeError:pass
        time.sleep(3)
    return [dict(r,**{k:v for k,v in extras[r['file']].items() if k!='file'},
                 image_path=str(ROOT/'data/yolo/images'/split/r['file']),group=r['file']) for r in records]


def outside(manifest):
    records=[]
    detector=YOLO(str(ROOT/'weights/best.pt'))
    people=YOLO(str(ROOT/'weights/yolo11n.pt'))
    entries=json.loads(manifest.read_text(encoding='utf-8-sig'))
    for entry in entries:
        path=ROOT/entry['file']
        frame=image(path)
        rec=raw_frame(frame,detector,people)
        boxes=entry['boxes']
        if entry.get('normalized',True):
            boxes=(np.asarray(boxes).reshape(-1,4)*[rec['w'],rec['h'],rec['w'],rec['h']]).tolist()
        if entry['truth'] and not boxes:
            raise ValueError('Outside positives require explicitly localized target boxes: '+str(path))
        records.append(dict(rec,file=entry['file'],group=entry['group'],image_path=str(path),truth=entry['truth'],gt_risk=boxes))
    return records


def collect_sources():
    entries=[]
    inputs=[('v4_external','sourcing_train.jsonl',True),('v4_field','train.jsonl',False)]
    if (ROOT/'data/v4_external/sourcing_extra_train.jsonl').exists():
        inputs.append(('v4_external','sourcing_extra_train.jsonl',True))
    for dirname,filename,normalized in inputs:
        path=ROOT/'data'/dirname/filename
        for row in map(json.loads,path.read_text(encoding='utf-8-sig').splitlines()):
            location=Path(row['file'])
            if location.is_absolute():location=location.relative_to(ROOT)
            entries.append({**row,'file':location.as_posix(),'normalized':'normal' in row.get('box_format','normalized' if normalized else 'pixel').lower()})
    assert len({r['file'] for r in entries})==len(entries)
    (OUT/'external_inputs.json').write_text(json.dumps(entries,ensure_ascii=False,indent=2),encoding='utf8')


def extract(records,target,external=False):
    matrices,labels,indices=[],[],[]
    boxes,counts=[],[]
    with ThreadPoolExecutor(4) as pool:
        for start in range(0,len(records),16):
            chunk=records[start:start+16]
            pairs=[proposals(r,r['gt_risk'] if external else None) for r in chunk]
            selected=[]
            for row,group in zip(chunk,pairs):
                if external and row['truth']:group=[p for p in group if any(iou(p[0],g)>=.15 for g in row['gt_risk'])]
                selected.append(group)
                counts.append(len(group))
            frames=list(pool.map(image,[r['image_path'] for r,group in zip(chunk,selected) if group]))
            frames=iter(frames)
            crops=[]
            geo=[]
            for index,(r,group) in enumerate(zip(chunk,selected),start):
                if not group:continue
                frame=next(frames)
                for pair in group:
                    crops.extend(views(frame,pair))
                    geo.append(pair[2]);boxes.append(pair[0][:4]);indices.append(index)
                    labels.append(int(any(iou(pair[0],gt)>=.15 for gt in r['gt_risk'])))
            if geo:matrices.append(np.column_stack((geo,embeddings(crops).reshape(len(geo),-1))).astype(np.float32))
            if start%480==0:print(target.stem,start,len(records),len(labels),flush=True)
    if not matrices:raise ValueError('No usable rows for '+str(target))
    np.savez_compressed(target,X=np.vstack(matrices),y=labels,idx=indices,box=boxes,count=counts,
                        files=[r['file'] for r in records],groups=[r['group'] for r in records],
                        truth=[r['truth'] for r in records])
    print(target.name,'images',len(records),'pairs',len(labels),'positive',sum(labels),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('splits',nargs='+',choices=['train','val','external'])
    p.add_argument('--manifest',type=Path,default=OUT/'external_inputs.json')
    a=p.parse_args()
    for split in a.splits:
        if split=='external' and a.manifest==OUT/'external_inputs.json':collect_sources()
        records=outside(a.manifest) if split=='external' else original(split)
        extract(records,OUT/(split+'_features.npz'),external=split=='external')
