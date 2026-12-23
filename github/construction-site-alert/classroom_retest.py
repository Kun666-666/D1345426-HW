"""Run the locked V4 replay on the learner's copy of the original images."""
from pathlib import Path
import shutil
from tempfile import mkdtemp
from datetime import datetime
import argparse
import v4_train_retest as replay


def main(import_dir=None):
    root = Path(__file__).resolve().parent
    if import_dir is None:
        receipts = sorted((root/'outputs/原始資料匯入').glob('*/匯入完成.json'))
        if not receipts:
            raise SystemExit('請先執行 05 完成資料匯入，或使用 --import-dir 指定先前的匯入資料夾。')
        import_dir = receipts[-1].parent
    if not (import_dir/'匯入完成.json').is_file():
        raise SystemExit('指定的資料夾缺少 05 的匯入完成紀錄。')
    data = import_dir/'data/yolo'
    images = data/'images/test'
    labels = data/'labels/test'
    if len(list(images.glob('*.jpg'))) != 3001 or len(list(labels.glob('*.txt'))) != 3001:
        raise SystemExit('請先執行 05 的原始資料匯入，完成 3,001 張測試照和標註的檢查。')
    out = root / 'outputs/照片重測'
    out.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix=datetime.now().strftime('%Y%m%d-%H%M%S-'), dir=out))
    for filename in ('selection_lock.json', 'external_inputs.json'):
        shutil.copyfile(root / 'results/v4_model' / filename, run / filename)
    print('本次測試結果將儲存在', run, flush=True)
    replay.OUT = run
    replay.main(data_root=data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--import-dir', type=Path, help='05 產生且含有匯入完成.json 的資料夾')
    main(parser.parse_args().import_dir)
