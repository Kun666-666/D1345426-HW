"""Image-based V4 person–excavator classifier and deployment entry point."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from relation_features import features, iou

ROOT = Path(__file__).resolve().parent
LO_SIZE, HI_SIZE = 512, 896
PERSON_MIN, MACHINE_MIN = .15, .08


def detections(pred):
    result = [[], []]
    for *coords, score, cls in pred.boxes.data.cpu().tolist():
        if int(cls) in (0, 1):
            result[int(cls)].append([*coords, score])
    return result


def raw_frame(frame, detector, people_detector):
    low_m, low_r = detections(detector.predict(frame, imgsz=LO_SIZE, rect=False, conf=.01, max_det=100, verbose=False)[0])
    hi_m, hi_r = detections(detector.predict(frame, imgsz=HI_SIZE, rect=False, conf=.01, max_det=100, verbose=False)[0])
    pred = people_detector.predict(frame,imgsz=640,rect=True,classes=[0],conf=.10,max_det=100,verbose=False)[0]
    return dict(w=frame.shape[1], h=frame.shape[0], people=[b[:5] for b in pred.boxes.data.cpu().tolist()],
                machines=low_m, risks=low_r, high_machines=hi_m, high_risks=hi_r)


def merged(detections, cutoff=.5):
    result=[]
    for b in sorted(detections,key=lambda item:-item[4]):
        if not any(iou(b,prior)>=cutoff for prior in result):
            result.append(b)
    return result


def matched(box,detections,cutoff):
    return max((b[4] for b in detections if iou(box,b)>=cutoff),default=0.)


def proposals(rec,teacher_boxes=None):
    low_r,hi_r=rec['risks'],rec['high_risks']
    machines=merged([b for b in rec['machines']+rec['high_machines'] if b[4]>=MACHINE_MIN])
    people=[p for p in rec['people'] if p[4]>=PERSON_MIN]
    proposals=list(people) if machines else [p for p in people if matched(p,low_r+hi_r,.1)>=.04]
    for p in merged([r for r in low_r+hi_r if r[4]>=.05]):
        if not any(iou(p,x)>=.22 for x in proposals):
            proposals.append(p)
    if teacher_boxes:
        for target in teacher_boxes:
            if not any(iou(target,x)>=.15 for x in proposals):
                proposals.append([*target,0.])
    pairs=[]
    w,h=rec['w'],rec['h']
    for p in (proposals if teacher_boxes else proposals[:30]):
        # A far low-score excavator can be a spurious candidate. Expose score and distance separately.
        default=[0,0,w,h,0.]
        geom=[features(p,m,w,h,len(people),len(machines)) for m in machines]
        if geom:
            best=min(range(len(geom)),key=lambda j:float(geom[j][12])+.20*(1-machines[j][4])+.04*float(np.hypot(*geom[j][:2])))
            m,vec=machines[best],geom[best]
        else:
            m=default;vec=features(p,m,w,h,len(people),0)
        det=np.asarray([matched(p,low_r,.1),matched(p,hi_r,.1),matched(p,low_r,.4),matched(p,hi_r,.4),
                        matched(p,people,.3),matched(m,rec['machines'],.3),matched(m,rec['high_machines'],.3)],np.float32)
        extras=np.r_[abs(vec[0]),abs(vec[1]),abs(vec[2]),np.hypot(vec[0],vec[1]),bool(machines),min(det[:2]),max(det[:2])]
        pairs.append((p,m,np.concatenate([vec,det,extras]).astype(np.float32)))
    return pairs


def crop(frame,box):
    h,w=frame.shape[:2]
    x1,y1,x2,y2=box
    x1,x2=np.clip([int(x1),int(np.ceil(x2))],0,w)
    y1,y2=np.clip([int(y1),int(np.ceil(y2))],0,h)
    view=frame[y1:y2,x1:x2]
    if not view.size:view=frame
    return cv2.resize(view,(224,224),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()


def views(frame,pair):
    p,m,_=pair
    cx,cy=(p[0]+p[2])/2,(p[1]+p[3])/2
    radius=max(20,1.6*(p[3]-p[1]),2.5*(p[2]-p[0]))
    local=[cx-radius,cy-radius,cx+radius,cy+radius]
    region=[min(p[0],m[0]),min(p[1],m[1]),max(p[2],m[2]),max(p[3],m[3])]
    dx,dy=(region[2]-region[0])*.05,(region[3]-region[1])*.05
    context=[region[0]-dx,region[1]-dy,region[2]+dx,region[3]+dy]
    return [crop(frame,local),crop(frame,context)]


@lru_cache(maxsize=1)
def encoder():
    import torch
    device='cuda' if torch.cuda.is_available() else 'cpu'
    with (ROOT/'weights/v4_dino_encoder.pt').open('rb') as f:
        return torch.jit.load(f,map_location=device).eval(),device


def embeddings(crops):
    import torch
    module,device=encoder()
    mean=torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
    result=[]
    with torch.inference_mode():
        for start in range(0,len(crops),24):
            x=torch.from_numpy(np.stack(crops[start:start+24])).to(device).permute(0,3,1,2).float()/255.
            v=module((x-mean)/std)
            result.append(torch.nn.functional.normalize(v,dim=1).cpu().numpy())
    return np.concatenate(result)


def matrix(frame,pairs):
    geometry=np.stack([p[2] for p in pairs])
    appearance=embeddings([view for pair in pairs for view in views(frame,pair)]).reshape(len(pairs),-1)
    return np.column_stack((geometry,appearance)).astype(np.float32)


GEOMETRY=43


def protected_features(x):
    values=x.copy()
    values[:,15]=values[:,33] # conventional person detector confidence, including for risk-only proposals
    values[:,29:33]=0.
    values[:,41:43]=0.
    return values


def blend_scores(new,prior,kind,weight):
    if kind=='linear':return (1-weight)*new+weight*prior
    if kind=='rescue':return np.maximum(weight*prior,new*(.50+.50*prior))
    if kind=='corroborate':return prior*(weight+(1-weight)*new)+.20*new
    return new


@lru_cache(maxsize=1)
def prior_bundle():
    import joblib
    return joblib.load(ROOT/'weights/relation_v2.joblib')


def prior_data(records,target_boxes):
    from relation_features import candidates,near_gate
    bundle=prior_bundle()
    cfg=bundle['config']
    pairs=[candidates(r,cfg['person_conf']) for r in records]
    flat=[g[2] for group in pairs for g in group]
    probs=iter(bundle['model'].predict_proba(np.stack(flat))[:,1]) if flat else iter([])
    total=[]
    for rec,group,boxes in zip(records,pairs,target_boxes):
        rel=[(g,next(probs)) for g in group]
        scores=[]
        for p in boxes:
            ratio=0.
            for (q,m,_),value in rel:
                if iou(q,p)>=.40:
                    ratio=max(ratio,value/cfg['relation_conf'])
                    if near_gate(q,m,cfg['margin']):ratio=max(ratio,value/cfg['near_conf'])
            if matched(p,rec['people'],.10)>=cfg['person_conf']:
                risk=matched(p,rec['risks'],.10)
                ratio=max(ratio,risk/cfg['risk_conf'])
            scores.append(ratio/(1+ratio))
        total.extend(scores)
    return np.asarray(total)


def head_scores(x,bundle):
    if bundle.get('protected'):x=protected_features(x)
    w=bundle['visual_weight']
    scores=np.zeros(len(x))
    if w<1:
        scores+=(1-w)*bundle['tree'].predict_proba(x[:,:GEOMETRY])[:,1]
    if w>0:
        scores+=w*bundle['visual'].predict_proba(x)[:,1]
    return scores


def analyze_v4(frame,detector,people_detector,policy,polygon=None,automatic=True,observations=None):
    from engine import analyze,inside
    if not automatic:
        return analyze(frame,detector,people_detector,polygon,automatic_machine=False,policy='baseline',observations=observations)
    rec=raw_frame(frame,detector,people_detector)
    people=[p for p in rec['people'] if p[4]>=.35]
    machines=merged([m for m in rec['machines']+rec['high_machines'] if m[4]>=.25])
    if observations is not None:observations.update(people=people,machines=machines)
    pairs=proposals(rec)
    probabilities=[]
    if pairs:
        x=matrix(frame,pairs) if policy['visual_weight'] else np.stack([p[2] for p in pairs])
        probabilities=head_scores(x,policy)
        if policy.get('late_fusion'):
            prior=prior_data([rec],[[p[0] for p in pairs]])
            probabilities=blend_scores(probabilities,prior,policy['late_fusion'],policy['prior_weight'])
    h,w=frame.shape[:2]
    out=frame.copy()
    events=[]
    zone=[(float(x)*w,float(y)*h) for x,y in polygon] if polygon else []
    if zone:
        overlay=out.copy()
        points=np.asarray(zone,dtype=np.int32)
        cv2.fillPoly(overlay,[points],(0,160,230));out=cv2.addWeighted(overlay,.16,out,.84,0)
        cv2.polylines(out,[points],True,(0,175,230),2)
    for p in people:
        x1,y1,x2,y2=map(int,p[:4])
        point=((x1+x2)/2,y2)
        if zone and inside(point,zone):
            events.append({'type':'configured_zone','box':[x1,y1,x2,y2],'confidence':p[4]})
        cv2.rectangle(out,(x1,y1),(x2,y2),(90,210,60),2)
        cv2.circle(out,tuple(map(int,point)),4,(90,210,60),-1)
    for m in machines:
        x1,y1,x2,y2=map(int,m[:4])
        cv2.rectangle(out,(x1,y1),(x2,y2),(245,190,30),2)
        cv2.putText(out,f'excavator {m[4]:.2f}',(x1,max(44,y1-4)),0,.52,(245,190,30),2)
    for pair,prob in zip(pairs,probabilities):
        if prob<policy['threshold']:continue
        x1,y1,x2,y2=map(int,pair[0][:4])
        events.append({'type':'v4_worker_risk','box':[x1,y1,x2,y2],'confidence':float(prob)})
        cv2.rectangle(out,(x1,y1),(x2,y2),(20,45,245),3)
        cv2.putText(out,f'risk {prob:.2f}',(x1,max(44,y1-5)),0,.55,(20,40,250),2)
    cv2.rectangle(out,(0,0),(w,36),(30,35,160) if events else (50,80,45),-1)
    cv2.putText(out,'V4 ALARM - REVIEW' if events else 'V4 NO ALERT - CHECK SITE',(10,25),0,.65,(255,255,255),2)
    return out,events
