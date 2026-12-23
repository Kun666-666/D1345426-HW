"""Learned 2-D person/excavator relations; never estimates a metric swing radius."""
import numpy as np
from pathlib import Path
from functools import lru_cache
from sklearn.base import BaseEstimator,TransformerMixin
FEATURE_VERSION=1
def iou(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]));y=max(0,min(a[3],b[3])-max(a[1],b[1]));inter=x*y
    return inter/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)
def features(person,machine,w,h,npeople,nmachines):
    a=np.asarray(person[:4],float);b=np.asarray(machine[:4],float);pw=max(1,a[2]-a[0]);ph=max(1,a[3]-a[1]);mw=max(1,b[2]-b[0]);mh=max(1,b[3]-b[1]);px=(a[0]+a[2])/2;py=(a[1]+a[3])/2;mx=(b[0]+b[2])/2;my=(b[1]+b[3])/2
    gx=max(b[0]-a[2],a[0]-b[2],0);gy=max(b[1]-a[3],a[1]-b[3],0)
    ix=max(0,min(a[2],b[2])-max(a[0],b[0]));iy=max(0,min(a[3],b[3])-max(a[1],b[1]))
    return np.clip(np.array([(px-mx)/mw,(py-my)/mh,(a[3]-b[3])/mh,(px-b[0])/mw,(a[3]-b[1])/mh,pw/mw,ph/mh,pw*ph/(mw*mh),iou(a,b),ix*iy/(pw*ph),gx/mw,gy/mh,np.hypot(gx/mw,gy/mh),float(b[0]<=px<=b[2] and b[1]<=a[3]<=b[3]),float(b[0]<=px<=b[2] and b[1]<=py<=b[3]),person[4],machine[4],pw/w,ph/h,mw/w,mh/h,px/w,py/h,mx/w,my/h,pw/ph,mw/mh,npeople,nmachines],dtype=np.float32),-20,20)
def candidates(rec,people_conf=.2):
    people=[b for b in rec['people'] if b[4]>=people_conf];machines=[b for b in rec['machines'] if b[4]>=.25]
    pairs=[]
    for person in people:
        if not machines:continue
        # One nearest visible machine per person; avoid duplicating one person across machines.
        machine=min(machines,key=lambda b:features(person,b,rec['w'],rec['h'],len(people),len(machines))[12])
        pairs.append((person,machine,features(person,machine,rec['w'],rec['h'],len(people),len(machines))))
    return pairs
def confirmed_score(rec,people_conf=.2):
    people=[b for b in rec['people'] if b[4]>=people_conf]
    return max((b[4] for b in rec['risks'] if any(iou(b,p)>=.1 for p in people)),default=0.)
def near_gate(person,machine,margin=.15):
    px=(person[0]+person[2])/2;py=person[3];dx=(machine[2]-machine[0])*margin;dy=(machine[3]-machine[1])*margin
    return machine[0]-dx<=px<=machine[2]+dx and machine[1]-dy<=py<=machine[3]+dy
def old_alarm(rec):
    if max((b[4] for b in rec['risks']),default=0)>=.58:return True
    for p in rec['people']:
        if p[4]<.35:continue
        px=(p[0]+p[2])/2;py=p[3]
        for m in rec['machines']:
            if m[4]<.25:continue
            dx=(m[2]-m[0])*.15;dy=(m[3]-m[1])*.15
            if m[0]-dx<=px<=m[2]+dx and m[1]-dy<=py<=m[3]+dy:return True
    return False

@lru_cache(maxsize=2)
def _read_bundle(path,mtime):
    import joblib
    return joblib.load(path)
def load_bundle():
    p=Path(__file__).resolve().parent/'weights/relation_v2.joblib'
    return _read_bundle(str(p),p.stat().st_mtime_ns) if p.exists() else None

class FeatureGroupScaler(BaseEstimator,TransformerMixin):
    def __init__(self,geometry_weight=1.):self.geometry_weight=geometry_weight
    def fit(self,X,y=None):return self
    def transform(self,X):
        out=X.copy();out[:,:29]*=self.geometry_weight;return out

def pair_key(rec,pair):
    return rec['file']+'|'+'|'.join(f'{v:.3f}' for v in list(pair[0][:4])+list(pair[1][:4]))

@lru_cache(maxsize=1)
def visual_encoder():
    import torch
    from torchvision.models import mobilenet_v3_small
    root=Path(__file__).resolve().parent
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=mobilenet_v3_small(weights=None);model.load_state_dict(torch.load(root/'weights/appearance_mobilenet.pth',map_location='cpu',weights_only=True));model.classifier=torch.nn.Identity();model.eval().to(device)
    return model,device

def appearance_embeddings(frame,pairs):
    import torch,cv2
    if not pairs:return np.zeros((0,1152),np.float32)
    h,w=frame.shape[:2];crops=[]
    for person,machine,feat in pairs:
        union=[min(person[0],machine[0]),min(person[1],machine[1]),max(person[2],machine[2]),max(person[3],machine[3])]
        for b in [union,person]:
            bw=max(2,b[2]-b[0]);bh=max(2,b[3]-b[1]);x1=max(0,int(b[0]-.05*bw));x2=min(w,int(b[2]+.05*bw)+1);y1=max(0,int(b[1]-.05*bh));y2=min(h,int(b[3]+.05*bh)+1)
            crop=frame[y1:y2,x1:x2];crops.append(cv2.resize(crop,(224,224))[:,:,::-1].copy())
    encoder,device=visual_encoder();output=[]
    mean=torch.tensor([.485,.456,.406],device=device)[None,:,None,None];std=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
    with torch.inference_mode():
        for i in range(0,len(crops),16):
            x=torch.from_numpy(np.stack(crops[i:i+16])).to(device).permute(0,3,1,2).float()/255
            output.append(encoder((x-mean)/std).cpu().numpy())
    return np.concatenate(output).reshape(len(pairs),1152)

@lru_cache(maxsize=3)
def visual_cache(split):
    p=Path(__file__).resolve().parent/'results/optimization_v2/appearance'/f'{split}.npz'
    z=np.load(p);return dict(zip(z['keys'],z['embeddings']))

def model_features(model,rec,pairs,frame=None):
    base=np.stack([p[2] for p in pairs])
    if model.n_features_in_<=29:return base
    if frame is not None:visual=appearance_embeddings(frame,pairs)
    else:
        cache=visual_cache(rec['split']);visual=np.stack([cache[pair_key(rec,p)] for p in pairs])
    return np.concatenate([base,visual],axis=1)

def scene_embedding(frames):
    import torch,cv2
    encoder,device=visual_encoder();x=np.stack([cv2.resize(f,(224,224))[:,:,::-1].copy() for f in frames])
    x=torch.from_numpy(x).to(device).permute(0,3,1,2).float()/255
    mean=torch.tensor([.485,.456,.406],device=device)[None,:,None,None];std=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
    with torch.inference_mode():
        z=encoder.features((x-mean)/std)
        return torch.cat([z.mean((2,3)),torch.nn.functional.adaptive_avg_pool2d(z,(2,2)).flatten(1)],dim=1).cpu().numpy()
