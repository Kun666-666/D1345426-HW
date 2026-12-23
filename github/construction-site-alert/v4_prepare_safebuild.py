"""Recreate vetted external examples, preserving source and project labels separately."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import quote

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
BASE = ROOT/'data/v4_external'
SOURCE = BASE/'safebuild'
URL = 'https://huggingface.co/datasets/peter23333/SafeBuild-Bench'
# Rows in the pinned release, after reading hazard descriptions and checking the original photos.
# Approximate worker bounds in normalized xyxy were added by the project's AI visual review.
# Source annotators supplied image-level hazard categories / descriptions, not these boxes.
RISK = {
    2727: [[.422,.516,.555,.678],[.464,.595,.602,.875]],
    3061: [[.545,.505,.567,.598],[.586,.466,.603,.532]],
}
NO_HAZARD = [79,113,1019,1161,1301,1716,2601,2695,3018]

def hash_image(image):
    arr = list(image.convert('RGB').resize((9,8)).convert('L').getdata())
    return sum(int(arr[y*9+x]>arr[y*9+x+1]) << (y*8+x) for y in range(8) for x in range(8))

def write_jsonl(path,rows):
    path.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows),encoding='utf8')

def main():
    revision=(SOURCE/'revision.txt').read_text().strip()
    rows=[json.loads(line) for line in (SOURCE/'metadata.jsonl').read_text(encoding='utf8').splitlines()]
    with (ROOT/'results/split_manifest.csv').open(encoding='utf-8-sig') as f:
        historical=list(csv.DictReader(f))
    historic_shas={row['sha256'] for row in historical}
    historic_dh=[(int(row['dhash'],16),row['split'],row['name']) for row in historical]
    assert len(historical)==9879 and len(rows)==3314
    accepted=[]
    audit=[]
    for n in list(RISK)+NO_HAZARD:
        source=rows[n]
        path=SOURCE/'review'/f'{n:04d}.jpg'
        with Image.open(path) as raw:
            im=ImageOps.exif_transpose(raw).convert('RGB')
            if im.size != raw.size: raise ValueError('Review normalized boxes after EXIF rotation')
            hashes=[hash_image(im),hash_image(ImageOps.mirror(im))]
        digest=sha256(path.read_bytes()).hexdigest()
        nearest=min((min((h^x).bit_count() for h in hashes),spl,nm)
                    for x,spl,nm in historic_dh)
        within_external=min((min((h^int(row['dhash'],16)).bit_count() for h in hashes) for row in accepted),default=64)
        match=digest in historic_shas or nearest[0]<=6 or within_external<=6
        audit.append({'id':source['id'],'exact_match_original':digest in historic_shas,'min_dhash_hamming':nearest[0],
                    'nearest_original_split':nearest[1],'nearest_original':nearest[2],
                    'min_dhash_hamming_vs_prior_external':within_external,'excluded':match})
        if match: continue
        truth=int(n in RISK)
        if not truth and source['gt_category_name_en']!='No Hazard':raise ValueError('Missing negative evidence')
        accepted.append({'file':path.relative_to(ROOT).as_posix(),'group':'safebuild_site_'+source['image_id'].split('-')[0],
            'truth':truth,'boxes':RISK.get(n,[]),'box_format':'normalized_xyxy','annotation_level':'expert-verified source image description',
            'box_source':'AI visual review of people referenced in source; approximate project boxes' if truth else None,
            'source_url':URL+'/blob/'+revision+'/'+quote(source['file_name']),
            'source_id':source['id'],'source_label':source['gt_category_name_en'],'source_description':source['gt_description'],
            'label_basis':'Source describes dangerous proximity; excavator and people are visible.' if truth else 'Expert-verified No Hazard category and visual check.',
            'sha256':digest,'dhash':f'{hashes[0]:016x}','data_use':'training_only','revision':revision,'license':'CC BY 4.0',
            'credit':'Yi Cui et al., SafeBuild-Bench, KDD 2026, DOI 10.1145/3770855.3817581'})
    write_jsonl(BASE/'sourcing_train.jsonl',accepted)
    write_jsonl(BASE/'safebuild_dedup.jsonl',audit)
    print('Accepted:', len(accepted),'positive',sum(r['truth'] for r in accepted),'negative',sum(not r['truth'] for r in accepted))
    print('Minimum distance to previous dataset',min(r['min_dhash_hamming'] for r in audit))

if __name__=='__main__':main()
