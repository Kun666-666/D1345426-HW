"""Build independent eLCOSH source-labelled records and keep Rekus solely for testing."""
import csv
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image, ImageOps

from v4_prepare_safebuild import BASE, ROOT, hash_image, write_jsonl


EXAMPLES = [
    (77, 351, 'elcosh_niosh_rekus', 'NIOSH/John Rekus/elcosh.org', 1, [],
     'The source describes an excavator operating near workers during excavation and shoring.'),
    (505, 874, 'elcosh_mount_sinai_chep', 'Mount Sinai/CHEP/elcosh.org', 1,
     [[.095, .497, .139, .574]], 'The source explicitly identifies the person behind the machine as exposed if its cab swings.'),
    (782, 512, 'elcosh_osha_southwest', 'OSHA Training Institute, Southwest Education Center/elcosh.org', 1,
     [[.200, .644, .245, .750], [.276, .625, .359, .750]],
     'The source identifies workers in the way of operating machinery; photo shows two trench workers beside a digging bucket.'),
    (801, 518, 'elcosh_osha_southwest', 'OSHA Training Institute, Southwest Education Center/elcosh.org', 0, [],
     'The source identifies keeping workers out of the trench while operating the backhoe as good practice.'),
]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]


def fingerprints(path):
    with Image.open(path) as raw:
        im = ImageOps.exif_transpose(raw).convert('RGB')
        assert im.size == raw.size
        return sha256(path.read_bytes()).hexdigest(), hash_image(im), hash_image(ImageOps.mirror(im)), im.size


def main():
    with (ROOT / 'results/split_manifest.csv').open(encoding='utf-8-sig') as stream:
        original = list(csv.DictReader(stream))
    reference = [(r['sha256'], int(r['dhash'], 16), r['name'], r['split']) for r in original]
    assert len(reference) == 9879
    for r in read_jsonl(BASE / 'sourcing_train.jsonl') + read_jsonl(ROOT / 'data/v4_field/train.jsonl'):
        p = ROOT / r['file']
        digest, dh, _, _ = fingerprints(p)
        reference.append((digest, dh, p.name, 'other_external'))
    output = []
    audit = []
    for n, rid, group, credit, truth, boxes, desc in EXAMPLES:
        p = BASE / 'elcosh' / f'full_{n}.jpg'
        sha, h, hm, size = fingerprints(p)
        nearest = min((min((h ^ dh).bit_count(), (hm ^ dh).bit_count()), name, split)
                      for _, dh, name, split in reference)
        exact = any(v[0] == sha for v in reference)
        assert not exact and nearest[0] > 6, (n, nearest)
        use = 'holdout_only' if n == 77 else 'training_only'
        output.append(dict(file=p.relative_to(ROOT).as_posix(), group=group, truth=truth, boxes=boxes,
                           box_format='normalized_xyxy', size=list(size), source_id=str(n), credit=credit,
                           source_url=f'https://elcosh.org/image/{rid}/i{n:06d}/{n}.html',
                           image_url=f'https://elcosh.org/record/images/{rid}.jpg', data_use=use,
                           source_label='Bad Practice' if truth else 'Good Practice', label_basis=desc,
                           annotation_level='publisher photograph and image-level safe/unsafe caption',
                           box_source='AI visual review; approximate project worker boxes' if boxes else None,
                           sha256=sha, dhash=f'{h:016x}',
                           license='eLCOSH Image Use Policy grants no-fee reproduction for noncommercial use with credit.',
                           license_url='https://www.elcosh.org/en/disclaimer.php'))
        audit.append(dict(source_id=n, data_use=use, references_checked=len(reference),
                          nearest_distance=nearest[0], nearest_filename=nearest[1], nearest_split=nearest[2],
                          exact_sha_match=exact, hamming_exclusion_threshold=6))
        reference.append((sha, h, p.name, use))
    write_jsonl(BASE / 'sourcing_extra_train.jsonl', [r for r in output if r['data_use'] == 'training_only'])
    write_jsonl(BASE / 'sourcing_holdout.jsonl', [r for r in output if r['data_use'] == 'holdout_only'])
    write_jsonl(BASE / 'elcosh_dedup.jsonl', audit)
    print([(r['source_id'], r['nearest_distance']) for r in audit])


if __name__ == '__main__':
    main()
