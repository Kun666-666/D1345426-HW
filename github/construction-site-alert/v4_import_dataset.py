"""Import the user's own three ConstructionSite 10k files into an isolated YOLO dataset."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import mkdtemp

from PIL import Image
import pyarrow.parquet as pq
import yaml

from prepare_data import boxes


ROOT = Path(__file__).resolve().parent
SOURCES = {
    'test.parquet': '8b6c5f6a96473d306f224df00927070e88e60fd05e6faab602eb3ecd5a8b10ea',
    'train-00001-of-00002.parquet': '07fd70b3e59bb6287ec5b33fb65cbedb7645e75663836c5f8ac6a445f1a3c924',
    'train-00002-of-00002.parquet': '2a4570e4c1714d1bb68d06fa41eed8850b14490808ac9f8c05d7dd124e23a3da',
}
# Hash each relative label path followed by NUL, UTF-8 text with LF line endings, then NUL.
# Entries follow the archived split manifest order. This verifies every serialized box coordinate.
LABEL_DIGEST = '3aba7e89ea484cc8f5b277b0e1e6d39a2f78c4ce857b7ce42ecf0a7979f9ebb1'


def select_raw():
    try:
        from tkinter import Tk, TclError, filedialog
    except ImportError:
        return input('請輸入三個 parquet 檔所在資料夾：').strip().strip('"')
    try:
        app = Tk()
    except TclError:
        return input('請輸入三個 parquet 檔所在資料夾：').strip().strip('"')
    try:
        app.withdraw()
        return filedialog.askdirectory(parent=app, mustexist=True, title='選擇包含 ConstructionSite 10k 三個 parquet 檔的資料夾')
    finally:
        app.destroy()


def verify_raw(raw):
    for name, expected in SOURCES.items():
        source = raw / name
        if not source.is_file():
            raise ValueError(f'找不到 {source}。請選擇直接含三個 parquet 檔的資料夾。')
        print('檢查原始檔 SHA-256：', name, flush=True)
        with source.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != expected:
            raise ValueError(f'{name} SHA-256 不符。此練習對應專題使用的固定資料版本。')


def manifest(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def restore_image(task):
    row, locked, source, raw_hash, yolo = task
    image_id = str(row['image_id'])
    origin = 'test' if source == 'test.parquet' else 'train'
    name = f'{origin}_{image_id}_{raw_hash[:8]}'
    split = locked['split']
    labels = boxes(row)
    rebuilt = {'name':name, 'split':split, 'source':source, 'image_id':image_id, 'sha256':raw_hash,
               'dhash':locked['dhash'], 'risk':str(int(any(b[0]==1 for b in labels))),
               'excavators':str(sum(b[0]==0 for b in labels))}
    if rebuilt != locked:
        raise ValueError(f'原始資料的身份或標註數量與封存清單不同：{name}')
    with Image.open(BytesIO(row['image']['bytes'])) as src:
        im = src.convert('RGB')
    grey = im.resize((9,8)).convert('L').tobytes()
    dh = sum((grey[i]>grey[i+1]) << (i-i//9) for i in range(72) if i%9 < 8)
    encoded = BytesIO()
    im.save(encoded, format='JPEG', quality=93)
    jpeg = encoded.getvalue()
    (yolo/'images'/split/(name+'.jpg')).write_bytes(jpeg)
    label = '\n'.join(' '.join(map(str,b)) for b in labels)
    (yolo/'labels'/split/(name+'.txt')).write_text(label,encoding='utf8')
    provenance = {'name':name,'split':split,'source':source,'image_id':image_id,'raw_sha256':raw_hash,
                  'jpeg_sha256':hashlib.sha256(jpeg).hexdigest(),'archived_dhash':locked['dhash'],
                  'current_dhash':f'{dh:016x}'}
    return rebuilt, provenance


def rebuild(raw, run):
    locked = manifest(ROOT/'results/split_manifest.csv')
    by_hash = {r['sha256']:r for r in locked}
    if len(locked) != len(by_hash) or len(locked) != 9879:
        raise ValueError('封存清單缺少唯一的 9,879 筆來源。')
    yolo = run/'data/yolo'
    for kind in ('images','labels'):
        for split in ('train','val','test'):
            (yolo/kind/split).mkdir(parents=True)
    seen = set()
    rebuilt, actual = [], []
    columns = ['image','image_id','excavator','rule_4_violation']
    with ThreadPoolExecutor(max_workers=4) as pool:
        for source in SOURCES:
            print('依原始檔雜湊與封存分割重建：', source, flush=True)
            for batch in pq.ParquetFile(raw/source).iter_batches(batch_size=16, columns=columns):
                jobs = []
                for row in batch.to_pylist():
                    sha = hashlib.sha256(row['image']['bytes']).hexdigest()
                    target = by_hash.get(sha)
                    if target and sha not in seen and target['source']==source and target['image_id']==str(row['image_id']):
                        seen.add(sha)
                        jobs.append((row,target,source,sha,yolo))
                for item, audit in pool.map(restore_image, jobs):
                    rebuilt.append(item)
                    actual.append(audit)
            print('已重建影像：', len(rebuilt), flush=True)
    if len(seen) != len(locked):
        raise ValueError(f'來源中只找到 {len(seen):,} 張封存影像。')
    output = run/'results'
    output.mkdir()
    write_csv(output/'split_manifest.csv', rebuilt)
    write_csv(output/'image_provenance.csv', actual)
    counts = {s:{'images':0,'risk_images':0,'excavators':0} for s in ('train','val','test')}
    for row in rebuilt:
        split = counts[row['split']]
        split['images'] += 1
        split['risk_images'] += int(row['risk'])
        split['excavators'] += int(row['excavators'])
    (output/'data_audit.json').write_text(json.dumps(counts,indent=2),encoding='utf8')
    config = {'path':str(yolo.resolve()),'train':'images/train','val':'images/val','test':'images/test',
              'names':{0:'excavator',1:'risk_person'}}
    (yolo/'data.yaml').write_text(yaml.safe_dump(config, allow_unicode=True), encoding='utf8')


def verify_outputs(run):
    results = run / 'results'
    reference = ROOT / 'results'
    before = manifest(reference/'split_manifest.csv')
    after = manifest(results/'split_manifest.csv')
    if len(before) != 9879 or after != before:
        raise ValueError('重建的分割清單與交付清單不同。')
    audit = json.loads((results/'data_audit.json').read_text(encoding='utf8'))
    if audit != json.loads((reference/'data_audit.json').read_text(encoding='utf8')):
        raise ValueError('資料分割的數量或標註彙整與封存紀錄不同。')
    yolo = run / 'data/yolo'
    config = yaml.safe_load((yolo/'data.yaml').read_text(encoding='utf8'))
    if Path(config['path']).resolve() != yolo.resolve():
        raise ValueError('data.yaml 資料根目錄錯誤。')
    for split in ('train','val','test'):
        names = {r['name'] for r in after if r['split'] == split}
        images = {f.stem for f in (yolo/config[split]).glob('*.jpg')}
        labels = {f.stem for f in (yolo/'labels'/split).glob('*.txt')}
        if names != images or names != labels:
            raise ValueError(f'{split} 影像與標註的檔名不完整。')
    digest = hashlib.sha256()
    for row in after:
        relative = f"{row['split']}/{row['name']}.txt"
        contents = (yolo/'labels'/relative).read_text(encoding='utf8')
        digest.update(relative.encode() + b'\x00' + contents.encode() + b'\x00')
    if digest.hexdigest() != LABEL_DIGEST:
        raise ValueError('YOLO 標註框座標和原專題的雜湊不符。')
    actual = manifest(results/'image_provenance.csv')
    reference_test = manifest(reference/'v4_model/runtime_3001.csv')
    expected_test = {r['file']:r['input_sha256'] for r in reference_test}
    test_images = {r['name']+'.jpg':r['jpeg_sha256'] for r in actual if r['split']=='test'}
    matched = sum(d == test_images.get(n) for n,d in expected_test.items())
    if len(expected_test)!=3001 or set(test_images)!=set(expected_test):
        raise ValueError('測試 JPEG 的檔名與原報告的 3,001 筆不同。')
    if matched != 3001:
        print(f'注意：本電腦輸出的 JPEG 中有 {3001-matched} 張與報告的位元雜湊不同；請查看 image_provenance.csv。')
    return {'data_yaml': str(yolo/'data.yaml'), 'images': len(after), 'splits': audit,
            'parquet_sha256': SOURCES, 'label_sha256': digest.hexdigest(), 'test_jpeg_sha256_matches':matched,
            'test_jpeg_compared':3001, 'current_dhash_differs':sum(r['current_dhash']!=r['archived_dhash'] for r in actual),
            'split_source':'Pinned manifest; source, image_id, raw SHA and reconstructed boxes independently verified.'}


def run_import(raw, parent):
    verify_raw(raw)
    parent.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix=datetime.now().strftime('%Y%m%d-%H%M%S-'), dir=parent))
    print('建立本次匯入資料夾：', run, flush=True)
    rebuild(raw, run)
    summary = verify_outputs(run)
    (run/'匯入完成.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf8')
    print('已核對 9,879 筆分割及全部 YOLO 標註座標。資料設定檔：', summary['data_yaml'])
    return run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, help='三個指定 parquet 檔所在資料夾')
    parser.add_argument('--output-parent', type=Path, default=ROOT/'outputs/原始資料匯入',
                        help='在此建立每次專屬的新資料夾')
    parser.add_argument('--verify-raw-only', action='store_true', help='只核對原始檔案的 SHA-256')
    args = parser.parse_args()
    selected = args.raw or select_raw()
    if not selected:
        sys.exit('已取消選擇資料夾。')
    source = Path(selected).expanduser().resolve()
    if args.verify_raw_only:
        verify_raw(source)
        print('三個 parquet 檔案皆與專題使用版本相符。')
    else:
        run_import(source, args.output_parent.expanduser().resolve())
