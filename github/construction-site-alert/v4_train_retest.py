"""Re-run every original held-out RGB image through the same V4 Demo entry point."""
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import time

import cv2
import joblib
import numpy as np
from ultralytics import YOLO
from v3_pipeline import inspect_frame
from v3_training import measures,sha,write_json,write_table
from v4_model import ROOT
from v4_train_extract import image

OUT=ROOT/'results/v4_model'


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def main(data_root=None):
    data_root = ROOT/'data/yolo' if data_root is None else Path(data_root)
    weight=ROOT/'weights/v4_policy.joblib'
    lock=json.loads((OUT/'selection_lock.json').read_text(encoding='utf8'))
    assert sha(weight)==lock['weights_sha256']
    if lock['selected']['visual_weight']>0:
        assert sha(ROOT/'weights/v4_dino_encoder.pt')==lock['encoder_sha256']
    for name,digest in lock['front_end'].items():
        assert sha(ROOT/'weights'/name)==digest
    digest=lock['weights_sha256'][:12]
    interim=OUT/('live_'+digest+'.partial.csv')
    evidence=OUT/'runtime_examples'
    evidence.mkdir(exist_ok=True)
    manifest={r['name']+'.jpg':int(r['risk']) for r in read_csv(ROOT/'results/split_manifest.csv') if r['split']=='test'}
    old={r['file']:r for r in read_csv(ROOT/'results/v3_training/rgb/test_predictions.csv')}
    v3={r['file']:int(r['actual']) for r in read_csv(ROOT/'results/v3_training/rgb/runtime_3001.csv')}
    assert len(manifest)==len(old)==len(v3)==3001
    records=read_csv(interim) if interim.exists() else []
    done={r['file'] for r in records}
    kinds=set(r['label'] for r in records)
    detector=YOLO(str(ROOT/'weights/best.pt'))
    people=YOLO(str(ROOT/'weights/yolo11n.pt'))
    policy=joblib.load(weight)
    start=time.perf_counter()
    with interim.open('a',encoding='utf-8',newline='') as stream:
        writer=None
        for idx,(name,truth) in enumerate(sorted(manifest.items())):
            if name in done:continue
            jpg=data_root/'images/test'/name
            lines=(data_root/'labels/test'/(jpg.stem+'.txt')).read_text(encoding='utf8').splitlines()
            assert truth==int(any(line.split()[0]=='1' for line in lines if line))==int(old[name]['truth'])
            frame=image(jpg)
            tick=time.perf_counter()
            marked,events,_=inspect_frame(frame,detector,people,policy,{'mode':'off'},None,True)
            ms=1000*(time.perf_counter()-tick)
            predicted=int(bool(events))
            label={(0,0):'TN',(0,1):'FP',(1,0):'FN',(1,1):'TP'}[(truth,predicted)]
            row=dict(file=name,truth=truth,V1=int(old[name]['v1']),V2=int(old[name]['v2']),V3=v3[name],V4=predicted,
                     fixed_120=int(old[name]['fixed_120']),label=label,events=len(events),
                     max_alert_score=round(max((e['confidence'] for e in events),default=0),6),
                     inference_ms=round(ms,2),input_sha256=sha(jpg))
            if writer is None:
                writer=csv.DictWriter(stream,fieldnames=list(row))
                if not records:writer.writeheader()
            writer.writerow(row);records.append(row)
            if label not in kinds:
                cv2.imencode('.jpg',marked)[1].tofile(evidence/(label+'_'+name))
                kinds.add(label)
            if (idx+1)%100==0:
                stream.flush()
                print('Original RGB Demo replay',idx+1,'/3001',flush=True)
    assert len(records)==len(set(r['file'] for r in records))==3001
    write_table(OUT/'runtime_3001.csv',records)
    fixed=[r for r in records if int(r['fixed_120'])]
    assert len(fixed)==120
    write_table(OUT/'runtime_120.csv',fixed)
    def metrics_set(rows):
        truth=[int(r['truth']) for r in rows]
        return {k:measures(truth,[int(r[k]) for r in rows]) for k in ('V1','V2','V3','V4')}
    full=metrics_set(records)
    assert full['V1']['FP']==122 and full['V1']['FN']==8 and full['V2']['FP']==71
    summary={'completed_utc':datetime.now(timezone.utc).isoformat(),'weights_sha256':lock['weights_sha256'],
             'image_source':'original held-out 3001 JPEGs, original per-file Rule 4 labels independently verified',
             'entry_point':'v3_pipeline.inspect_frame via v4_model.analyze_v4, image zone disabled, no manual zone',
             'V1_V2_source':'published historical common split; V3 matched per-file 3001 live replay',
             'full_test':full,'fixed_120':metrics_set(fixed),'counts':{'total':len(records),'fixed':len(fixed)},
             'max_acceptable_FP':70,'max_acceptable_FN':7,
             'joint_acceptance':full['V4']['FP']<=70 and full['V4']['FN']<=7,
             'last_segment_wall_seconds':round(time.perf_counter()-start,2),
             'median_ms_per_image':float(np.median([float(r['inference_ms']) for r in records])),
             'examples':'first lexically sorted image in each observed TP/TN/FP/FN category, post-lock'}
    changes={}
    for version in ('V1','V2','V3'):
        changes[version]={}
        for truth in (0,1):
            selected=[r for r in records if int(r['truth'])==truth]
            changes[version][str(truth)]={'previous_wrong_now_correct':sum(int(r[version])!=truth==int(r['V4']) for r in selected),
                                          'previous_correct_now_wrong':sum(int(r[version])==truth!=int(r['V4']) for r in selected)}
    summary['paired_changes_by_truth']=changes
    write_json(OUT/'runtime_3001.json',summary)
    external=json.loads((OUT/'external_inputs.json').read_text(encoding='utf8'))
    groups={r['group'] for r in external}
    holdout_path=ROOT/'data/v4_external/sourcing_holdout.jsonl'
    if holdout_path.exists():
        rows=[]
        for line in holdout_path.read_text(encoding='utf-8-sig').splitlines():
            case=json.loads(line)
            assert case['group'] not in groups and case['data_use']=='holdout_only'
            img=ROOT/case['file']
            assert sha(img)==case['sha256']
            marked,events,_=inspect_frame(image(img),detector,people,policy,{'mode':'off'})
            preview=evidence/('external_'+img.name)
            cv2.imencode('.jpg',marked)[1].tofile(preview)
            rows.append(dict(file=case['file'],group=case['group'],source_url=case['source_url'],truth=case['truth'],
                             prediction=int(bool(events)),events=events,output=preview.relative_to(ROOT).as_posix()))
        write_json(OUT/'runtime_independent.json',{'weights_sha256':lock['weights_sha256'],'cases':rows})
    interim.unlink()
    print(json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
