"""Convert supplied ConstructionSite parquet files; preserve official test; audit duplicates."""
from pathlib import Path
import argparse, hashlib, json, random, io, csv
import pyarrow.parquet as pq
from PIL import Image
import yaml

ROOT=Path(__file__).resolve().parent
def boxes(row):
    out=[]
    for cls, vals in [(0,row.get('excavator') or []),(1,(row.get('rule_4_violation') or {}).get('bounding_box') or [])]:
        for box in vals:
            if len(box)!=4: continue
            x1,y1,x2,y2=map(float,box)
            x1,y1,x2,y2=[max(0,min(1,v)) for v in [x1,y1,x2,y2]]
            if x2>x1 and y2>y1: out.append((cls,(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--raw',default=str(ROOT/'data/raw'));a=p.parse_args()
    raw=Path(a.raw); out=ROOT/'data/yolo'; records=[]; seen={}; random.seed(42)
    sources=[('test',raw/'test.parquet')]+[('train',x) for x in sorted(raw.glob('train*.parquet'))]
    if len(sources)<3 or not all(x.exists() for _,x in sources): raise SystemExit('Need test.parquet and two training parquet files. Use --raw PATH.')
    for original,file in sources:
        print('Reading',file.name,flush=True)
        for batch in pq.ParquetFile(file).iter_batches(batch_size=32):
            for row in batch.to_pylist():
                data=row['image']['bytes']; sha=hashlib.sha256(data).hexdigest(); image_id=row['image_id']
                if sha in seen: continue
                split='test' if original=='test' else ('val' if int(sha[:8],16)%5==0 else 'train')
                # Identical / low-resolution perceptual groups share split; test has priority.
                im=Image.open(io.BytesIO(data)).convert('RGB'); grey=im.resize((9,8)).convert('L'); pix=list(grey.getdata())
                dh=sum((pix[y*9+x]>pix[y*9+x+1])<<(y*8+x) for y in range(8) for x in range(8))
                prior=seen.get(('dhash',dh))
                if prior and prior=='test' and original=='train': continue
                if prior and original=='train': split=prior
                seen[sha]=split;seen[('dhash',dh)]=split
                name=f'{original}_{image_id}_{sha[:8]}'
                for sub in ['images','labels']: (out/sub/split).mkdir(parents=True,exist_ok=True)
                im.save(out/'images'/split/(name+'.jpg'),quality=93)
                labs=boxes(row)
                (out/'labels'/split/(name+'.txt')).write_text('\n'.join(' '.join(map(str,b)) for b in labs),encoding='utf-8')
                records.append(dict(name=name,split=split,source=file.name,image_id=image_id,sha256=sha,dhash=f'{dh:016x}',risk=int(any(b[0]==1 for b in labs)),excavators=sum(b[0]==0 for b in labs)))
        print(file.name,len(records),flush=True)
    (out/'data.yaml').write_text(yaml.safe_dump({'path':str(out),'train':'images/train','val':'images/val','test':'images/test','names':{0:'excavator',1:'risk_person'}},allow_unicode=True),encoding='utf-8')
    (ROOT/'results').mkdir(exist_ok=True)
    with (ROOT/'results/split_manifest.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
    stats={s:{'images':sum(r['split']==s for r in records),'risk_images':sum(r['risk'] for r in records if r['split']==s),'excavators':sum(r['excavators'] for r in records if r['split']==s)} for s in ['train','val','test']}
    (ROOT/'results/data_audit.json').write_text(json.dumps(stats,indent=2),encoding='utf-8');print(stats,flush=True)
if __name__=='__main__': main()
