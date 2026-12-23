"""Prepare documented excavator hazard photos and screen against the original course corpus."""
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'data/v4_field'
RESULT=ROOT/'results/v4_field'
SOURCES={
    'oregon':('Oregon DOT / OACES bridge maintenance safety workshop',
              'https://www.oregon.gov/ODOT/Programs/T2/Documents/2019%20Bridge%20Workshop/3%20Safety.pdf'),
    'japan':('MLIT Chugoku Regional Development Bureau, FY2019 Case 1',
             'https://www.cgr.mlit.go.jp/jikokankei/data/R1/R1_jirei_eigoka.pdf'),
    'singapore':('Workplace Safety and Health Council, Landscape and Horticulture Management',
                 'https://www.tal.sg/wshc/-/media/TAL/Wshc/Resources/Publications/WSH-Guidelines/Files/WSH-Guidelines-on-Landscape-and-Horticulture-Management_resized.pdf')}
# Coordinates were added after visual inspection. These are visibly exposed workers only.
# Source documents describe the hazard at scene level and do not provide these boxes.
SAMPLES=[
    ('oregon',27,1,None,[[505,90,568,217]],'Worker standing on the bucket in a river at bridge works. Training slide asking the audience to identify the unsafe act.','photo'),
    ('japan',2,1,[1,50,717,540],[[152,0,315,297]],'Case 1 illustrates a worker performing splash containment in the working radius of the backhoe. Left scene only, excluding diagram, captions and close-up.','photographic reconstruction'),
    ('singapore',42,1,None,[[14,0,217,371]],'Fig. 54, the prohibited swing-area example. Foreground worker beside the excavator attachment.','guideline demonstration photo')]

def bits(values):
    return int.from_bytes(np.packbits(values.reshape(-1)).tobytes(),'big')

def signatures(image):
    import cv2
    gray=cv2.cvtColor(np.asarray(image.convert('RGB')),cv2.COLOR_RGB2GRAY)
    small=cv2.resize(gray,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32)
    frequencies=cv2.dct(small)[:8,:8].ravel()[1:]
    grad=cv2.resize(gray,(9,8),interpolation=cv2.INTER_AREA)
    return bits(frequencies>np.median(frequencies)),bits(grad[:,1:]>grad[:,:-1])

def indexed(row):
    path=ROOT/'data/yolo/images'/row['split']/(row['name']+'.jpg')
    with Image.open(path) as photo:
        photo.draft('RGB',(256,256))
        p,d=signatures(photo)
    return row['name'],row['split'],f'{p:016x}',f'{d:016x}'

def get_index():
    path=RESULT/'course_image_index.csv'
    if not path.exists():
        with (ROOT/'results/split_manifest.csv').open(encoding='utf-8-sig') as src:
            rows=list(csv.DictReader(src))
        with ThreadPoolExecutor(6) as pool, path.with_suffix('.tmp').open('w',newline='',encoding='utf8') as dst:
            writer=csv.writer(dst);writer.writerow(['name','split','phash','dhash'])
            writer.writerows(pool.map(indexed,rows))
        path.with_suffix('.tmp').replace(path)
    with path.open(encoding='utf8') as src:return list(csv.DictReader(src))

def extract():
    from pypdf import PdfReader
    photos=BASE/'images'
    photos.mkdir(parents=True,exist_ok=True)
    specs=[]
    for source,page,idx,crop,boxes,evidence,kind in SAMPLES:
        doc=BASE/'documents'/(source+'.pdf')
        image=PdfReader(doc).pages[page-1].images[idx].image.convert('RGB')
        if crop:image=image.crop(crop)
        target=photos/(source+f'-p{page}.jpg')
        image.save(target,quality=96)
        specs.append({'file':str(target),'group':source+f'-p{page}','filename':target.name,'truth':1,
                      'label_type':'documented_excavator_worker_exposure','boxes':boxes,'size':list(image.size),
                      'photo_kind':kind,'annotation_scope':'publisher scene label, project-added pixel xyxy worker box; other people unlabelled',
                      'publisher':SOURCES[source][0],'url':SOURCES[source][1],'page':page,'evidence':evidence,
                      'document_sha256':hashlib.sha256(doc.read_bytes()).hexdigest(),
                      'image_sha256':hashlib.sha256(target.read_bytes()).hexdigest()})
    (BASE/'source_photos.json').write_text(json.dumps(specs,ensure_ascii=False,indent=2),encoding='utf8')

def audit():
    RESULT.mkdir(parents=True,exist_ok=True)
    original=get_index(); assert len(original)==9879
    original=[(r['name'],r['split'],int(r['phash'],16),int(r['dhash'],16)) for r in original]
    rows=json.loads((BASE/'source_photos.json').read_text(encoding='utf8'))
    with (ROOT/'results/split_manifest.csv').open(encoding='utf-8-sig') as src:
        source_hashes={r['sha256'] for r in csv.DictReader(src)}
    seen=[]
    for row in rows:
        photo=Image.open(row['file']).convert('RGB')
        candidates=[signatures(photo),signatures(photo.transpose(Image.Transpose.FLIP_LEFT_RIGHT))]
        ph,dh=candidates[0]
        comparisons=[(min((ph1^p).bit_count()+(dh1^d).bit_count() for ph1,dh1 in candidates),name,split) for name,split,p,d in original]
        suspicious=[name for name,split,p,d in original
                    if any((ph1^p).bit_count()<=6 or ((ph1^p).bit_count()<=12 and (dh1^d).bit_count()<=8) for ph1,dh1 in candidates)]
        assert row['image_sha256'] not in source_hashes and not suspicious,suspicious
        assert not any((ph^other).bit_count()<7 for other in seen)
        seen.append(ph)
        row['nearest_combined_distance'],row['nearest_original'],row['nearest_split']=min(comparisons)
        row['screened_originals']=len(original)
    (BASE/'train.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf8')
    print('External images',len(rows),'checked against original course photos',len(original),flush=True)

if __name__=='__main__':
    import sys
    if 'extract' in sys.argv:extract()
    else:audit()
