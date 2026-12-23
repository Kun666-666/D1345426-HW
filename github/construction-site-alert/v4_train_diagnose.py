"""Post-lock diagnostic for the 24 positive images. No refitting or threshold changes."""
import csv
import json
import joblib
import numpy as np
from ultralytics import YOLO
from v3_training import sha,write_json,write_table
from v4_model import ROOT,raw_frame,proposals,head_scores,matrix,prior_data,blend_scores,iou
from v4_train_extract import image

def main():
    out=ROOT/'results/v4_model'
    assert (out/'runtime_3001.json').is_file()
    weight=ROOT/'weights/v4_policy.joblib'
    lock=json.loads((out/'selection_lock.json').read_text())
    assert sha(weight)==lock['weights_sha256']
    policy=joblib.load(weight)
    detector=YOLO(str(ROOT/'weights/best.pt'))
    people=YOLO(str(ROOT/'weights/yolo11n.pt'))
    with (out/'runtime_3001.csv').open(encoding='utf-8-sig') as f:
        positives=[r for r in csv.DictReader(f) if int(r['truth'])]
    result=[]
    for original in positives:
        p=ROOT/'data/yolo/images/test'/original['file']
        frame=image(p);h,w=frame.shape[:2]
        gt=[]
        for line in (ROOT/'data/yolo/labels/test'/(p.stem+'.txt')).read_text().splitlines():
            cls,cx,cy,bw,bh=map(float,line.split())
            if cls==1:gt.append([(cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h])
        rec=raw_frame(frame,detector,people)
        pairs=proposals(rec);scores=np.array([])
        if pairs:
            x=matrix(frame,pairs) if policy['visual_weight'] else np.stack([pair[2] for pair in pairs])
            scores=head_scores(x,policy)
            if policy.get('late_fusion'):
                base=prior_data([rec],[[pair[0] for pair in pairs]])
                scores=blend_scores(scores,base,policy['late_fusion'],policy['prior_weight'])
        hits=np.array([max(iou(pair[0],g) for g in gt)>=.15 for pair in pairs],dtype=bool)
        matching=scores[hits]
        assert int(np.any(scores>=policy['threshold']))==int(original['V4'])
        if int(original['V4']):
            kind='alert_matches_person' if np.any(matching>=policy['threshold']) else 'image_alert_on_other_box'
        else:
            kind='matched_candidate_below_threshold' if hits.any() else 'no_matching_candidate'
        result.append(dict(file=p.name,image_outcome=original['label'],candidate_boxes=len(pairs),
                    risk_annotation_boxes=len(gt),matching_candidates=int(hits.sum()),diagnosis=kind,
                    best_matching_score=float(matching.max()) if len(matching) else None,
                    threshold=policy['threshold']))
    assert len(result)==24
    write_table(out/'positives_diagnostic.csv',result)
    counts={k:sum(r['diagnosis']==k for r in result) for k in sorted({r['diagnosis'] for r in result})}
    write_json(out/'positives_diagnostic.json',dict(weights_sha256=lock['weights_sha256'],
               scope='post-freeze all 24 GT-positive test images, loose IoU 0.15 for candidate-to-annotated-person matching; not mAP',
               counts=counts))
    print(counts)

if __name__=='__main__':main()
