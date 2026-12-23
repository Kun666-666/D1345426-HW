"""Image-space fences. No metric radius or crane ground projection is inferred."""
from dataclasses import dataclass
import cv2, numpy as np
from relation_features import load_bundle,candidates,iou,model_features

def inside(point, polygon):
    return len(polygon)>=3 and cv2.pointPolygonTest(np.asarray(polygon,dtype=np.float32),tuple(map(float,point)),False)>=0

@dataclass
class AlarmState:
    hold_seconds:float=1.0
    active:bool=False
    clear_since:float|None=None
    def update(self, danger, now):
        started=bool(danger and not self.active)
        if danger: self.active=True; self.clear_since=None
        elif self.active:
            if self.clear_since is None: self.clear_since=now
            if now-self.clear_since>=self.hold_seconds: self.active=False
        return self.active,started

def analyze(frame, detector, people_detector=None, polygon=None, margin=0.15, conf=0.25, automatic_machine=True, policy=None, relation_conf=None, observations=None):
    bundle=None if policy in (None,'baseline') else (policy if isinstance(policy,dict) else load_bundle())
    pc=bundle['config']['person_conf'] if bundle else .35
    out=frame.copy(); h,w=frame.shape[:2]; persons=[]; machines=[]; learned=[]
    pred=detector.predict(frame,imgsz=512,rect=False,conf=min(conf,.25),verbose=False)[0] if automatic_machine else None
    for b in ([] if pred is None else pred.boxes):
        xy=b.xyxy[0].cpu().numpy().astype(float); score=float(b.conf[0]); cls=int(b.cls[0])
        if cls==0 and score>=.25: machines.append((xy,score))
        elif cls==1 and score>=conf: learned.append((xy,score))
    if people_detector is not None:
        p=people_detector.predict(frame,imgsz=640,rect=True,classes=[0],conf=pc,verbose=False)[0]
        persons=[(b.xyxy[0].cpu().numpy().astype(float),float(b.conf[0])) for b in p.boxes]
    if observations is not None:
        observations.update(people=[[*xy.tolist(), score] for xy,score in persons],
                            machines=[[*xy.tolist(), score] for xy,score in machines])
    relation_scores={};near_scores={};visual_scores={}
    if bundle and automatic_machine:
        rec={'w':w,'h':h,'people':[list(xy)+[score] for xy,score in persons],'machines':[list(xy)+[score] for xy,score in machines]}
        pairs=candidates(rec,pc)
        if pairs:
            if hasattr(bundle['model'],'n_features_in_'):matrix=model_features(bundle['model'],rec,pairs,frame)
            else:matrix=np.stack([x[2] for x in pairs])
            probs=bundle['model'].predict_proba(matrix)[:,1]
            relation_scores={tuple(pair[0][:4]):float(q) for pair,q in zip(pairs,probs)}
            if 'visual_model' in bundle:
                vp=bundle['visual_model'].predict_proba(model_features(bundle['visual_model'],rec,pairs,frame))[:,1]
                visual_scores={tuple(pair[0][:4]):float(q) for pair,q in zip(pairs,vp)}
            from relation_features import near_gate
            near_scores={tuple(pair[0][:4]):float(q) for pair,q in zip(pairs,probs) if near_gate(pair[0],pair[1],margin)}
        learned=[(xy,s) for xy,s in learned if any(iou(xy,p)>=.1 for p,ps in persons)]
    events=[]; zones=[]
    if polygon: zones.append(('configured_zone',[(float(x)*w,float(y)*h) for x,y in polygon]))
    for xy,score in machines:
        x1,y1,x2,y2=xy; dx=(x2-x1)*margin; dy=(y2-y1)*margin
        # A visual warning envelope; explicitly not a real swing radius.
        zone=[(max(0,x1-dx),max(0,y1-dy)),(min(w,x2+dx),max(0,y1-dy)),(min(w,x2+dx),min(h,y2+dy)),(max(0,x1-dx),min(h,y2+dy))]
        zones.append(('image_proximity',zone))
    overlay=out.copy()
    for typ,z in zones:
        cv2.fillPoly(overlay,[np.asarray(z,dtype=np.int32)],(0,180,255));cv2.polylines(out,[np.asarray(z,dtype=np.int32)],True,(0,180,255),2)
    out=cv2.addWeighted(overlay,.16,out,.84,0)
    for xy,score in persons:
        x1,y1,x2,y2=map(int,xy); foot=((x1+x2)/2,y2)
        types=[typ for typ,z in zones if inside(foot,z) and (not bundle or typ=='configured_zone')]
        if types:events.append({'type':'+'.join(types),'box':[x1,y1,x2,y2],'confidence':score})
        relation=relation_scores.get(tuple(map(float,xy)),0.)
        near=near_scores.get(tuple(map(float,xy)),0.)
        relation_pass=relation>=(relation_conf if relation_conf is not None else bundle['config']['relation_conf']) if bundle else False
        near_pass=near>=bundle['config'].get('near_conf',2) if bundle else False
        if bundle and 'visual_model' in bundle:
            visual=visual_scores.get(tuple(map(float,xy)),0.)
            relation_pass=relation_pass and visual>=bundle['config']['visual_strong'];near_pass=near_pass and visual>=bundle['config']['visual_floor']
        if bundle and automatic_machine and (relation_pass or near_pass):
            types.append('relation_risk');events.append({'type':'relation_risk','box':[x1,y1,x2,y2],'confidence':relation})
        color=(30,30,240) if types else (90,210,60)
        cv2.rectangle(out,(x1,y1),(x2,y2),color,2);cv2.circle(out,tuple(map(int,foot)),4,color,-1)
    for xy,score in machines:
        x1,y1,x2,y2=map(int,xy);cv2.rectangle(out,(x1,y1),(x2,y2),(255,190,20),2);cv2.putText(out,f'excavator {score:.2f}',(x1,max(y1-5,15)),0,.5,(255,190,20),1)
    for xy,score in learned:
        x1,y1,x2,y2=map(int,xy);cv2.rectangle(out,(x1,y1),(x2,y2),(0,0,255),3);cv2.putText(out,f'learned risk {score:.2f}',(x1,max(15,y1-5)),0,.5,(0,0,255),1)
        events.append({'type':'learned_rule4','box':[x1,y1,x2,y2],'confidence':score})
    cv2.rectangle(out,(0,0),(w,36),(20,20,160) if events else (50,80,40),-1)
    cv2.putText(out,'ALARM - REVIEW REQUIRED' if events else 'NO ALERT (NOT A SAFETY GUARANTEE)',(10,25),0,.6,(255,255,255),2)
    return out,events
