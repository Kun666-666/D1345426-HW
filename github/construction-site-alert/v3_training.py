"""Train and evaluate the V3 person–excavator relation model.

Run these stages from the project environment:
    python -X utf8 v3_training.py train
    python -X utf8 v3_training.py evaluate
    python -X utf8 v3_training.py labels
    python -X utf8 v3_training.py pixels --labels results/v3_training/source_labels
    python -X utf8 v3_training.py rgb-train
    python -X utf8 v3_training.py rgb-evaluate
    python -X utf8 v3_training.py rgb-retest
    python -X utf8 v3_training.py rgb-retest-all

The first two stages reproduce the geometry-only reference. The RGB stages
extract fresh detector outputs on original and reflected train photos, fit
the relation models, lock the validation settings, score the historical test
set, and rerun the deployed model on 120 original images.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

from relation_features import candidates, confirmed_score, iou, near_gate, old_alarm

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/v3_training"
CACHE = ROOT / "results/optimization_v2"
ARTIFACT = ROOT / "weights/v3_relation.joblib"
PC = 0.35
SEED = 42
MODES = ["original", "repeat_control", "horizontal_flip"]
POLICY = {
    "seeds": [SEED],
    "person_conf": PC, "machine_conf": 0.25,
    "model_family": "ExtraTreesClassifier",
    "n_estimators": 250, "class_weight": "balanced",
    "min_samples_leaf_grid": [2, 4, 8],
    "near_conf_grid": [0.015, 0.03, 0.05, 0.1, 0.2],
    "relation_conf_grid": [0.35, 0.65, 0.90],
    "risk_conf_grid": [0.15, 0.35, 0.58, 0.70, 0.85],
    "margin_grid": [0.15, 0.30],
    "fit": "all original training pairs; matched controls from 37 risk and equal-count seeded challenging negatives",
    "CV": "for each mode choose leaf by 3-fold training-only original pair AP grouped by source image; transformed/duplicate copies belong only to fit folds",
    "threshold_selection": "Prefer jointly strictly lower validation FP and FN than V1, then nonworse, then highest F1; tie break recall and fewest FP",
    "deployed_candidate": "horizontal_flip predesignated before evaluation; controls are ablations",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def write_table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_split(split):
    source = CACHE / f"{split}_detections.jsonl"
    with source.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def flip_boxes(boxes, width):
    """Reflect continuous xyxy box boundaries in image space; preserve scores."""
    return [[width - x2, y1, width - x1, y2, *extra] for x1, y1, x2, y2, *extra in boxes]


def reflect(record):
    return {**record, **{k: flip_boxes(record[k], record["w"]) for k in ("people", "machines", "risks", "gt_risk")}}


def prepare_copies(train):
    positive = [r for r in train if r["truth"]]
    negatives = [r for r in train if not r["truth"] and candidates(r, PC)]
    rng = np.random.default_rng(SEED)
    ids = rng.choice(len(negatives), len(positive), replace=False)
    return sorted(positive + [negatives[i] for i in ids], key=lambda r: r["file"])


def training_arrays(records):
    matrix, labels, groups = [], [], []
    for r in records:
        for person, _, features in candidates(r, PC):
            matrix.append(features)
            labels.append(int(any(iou(person, gt) >= 0.10 for gt in r["gt_risk"])))
            groups.append(r["file"])
    return np.asarray(matrix, dtype="float32"), np.asarray(labels, dtype=int), np.asarray(groups)


def measures(truth, flags):
    truth, flags = np.asarray(truth, dtype=bool), np.asarray(flags, dtype=bool)
    tp = int(np.sum(truth & flags))
    fp = int(np.sum(~truth & flags))
    fn = int(np.sum(truth & ~flags))
    tn = int(np.sum(~truth & ~flags))
    return {"images": len(flags), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": tp / max(tp+fp, 1), "recall": tp / max(tp+fn, 1),
            "f1": 2*tp / max(2*tp + fp + fn, 1)}


def make_model(leaf):
    return ExtraTreesClassifier(n_estimators=250, min_samples_leaf=leaf,
                                class_weight="balanced", random_state=SEED, n_jobs=4)


def scores(records, model, margins):
    pairs_by_image = [candidates(r, PC) for r in records]
    indices = np.asarray([idx for idx, group in enumerate(pairs_by_image) for _ in group], dtype=int)
    pairs = [pair for group in pairs_by_image for pair in group]
    prob = model.predict_proba(np.asarray([p[2] for p in pairs]))[:, 1] if pairs else np.zeros(0)
    overall = np.zeros(len(records))
    np.maximum.at(overall, indices, prob)
    near = {}
    for margin in margins:
        ok = np.asarray([near_gate(p, m, margin) for p, m, _ in pairs], dtype=bool)
        near[margin] = np.zeros(len(records))
        np.maximum.at(near[margin], indices[ok], prob[ok])
    confirmed = np.asarray([confirmed_score(r, PC) for r in records])
    return overall, near, confirmed


def predict(score_arrays, cfg):
    overall, near, confirmed = score_arrays
    return ((overall >= cfg["relation_conf"]) | (near[cfg["margin"]] >= cfg["near_conf"])
            | (confirmed >= cfg["risk_conf"]))


def choose_thresholds(model, val, name, baseline):
    truth = [r["truth"] for r in val]
    score_arrays = scores(val, model, POLICY["margin_grid"])
    rows = []
    for margin in POLICY["margin_grid"]:
        for near in POLICY["near_conf_grid"]:
            for high in POLICY["relation_conf_grid"]:
                for risk in POLICY["risk_conf_grid"]:
                    cfg = {"run": name, "person_conf": PC, "margin": margin,
                           "near_conf": near, "relation_conf": high, "risk_conf": risk}
                    rows.append({**cfg, **measures(truth, predict(score_arrays, cfg))})
    def rank(row):
        return (row["FP"] < baseline["FP"] and row["FN"] < baseline["FN"],
                row["FP"] <= baseline["FP"] and row["FN"] <= baseline["FN"],
                row["f1"], row["recall"], -row["FP"])
    return max(rows, key=rank), rows


def train_model(real_records=None):
    OUT.mkdir(exist_ok=True, parents=True)
    write_json(OUT / "protocol.json", POLICY)
    train, val = load_split("train"), load_split("val")
    assert len(train) == 5426 and len(val) == 1452
    assert {r["file"] for r in train}.isdisjoint(r["file"] for r in val)
    chosen = prepare_copies(train)
    flip = [reflect(r) for r in chosen]
    for original, mirrored in zip(chosen, flip):
        for key in ("people", "machines", "risks", "gt_risk"):
            assert np.allclose(reflect(mirrored)[key], original[key])
    write_json(OUT / "augmentation_manifest.json", [
        {"source": r["file"], "split": "train", "width": r["w"], "height": r["h"],
         "rule4": r["truth"], "original_risk_boxes": r["gt_risk"], "flipped_risk_boxes": flipped["gt_risk"]}
        for r, flipped in zip(chosen, flip)])
    original = training_arrays(train)
    real_controls, real_flips = real_records if real_records is not None else (chosen, flip)
    assert [r["file"] for r in real_controls] == [r["file"] for r in chosen]
    assert [r["file"] for r in real_flips] == [r["file"] for r in chosen]
    copies = {"repeat_control": training_arrays(real_controls), "horizontal_flip": training_arrays(real_flips)}
    X, y, groups = original
    cv = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(X, y, groups))
    cv_rows, thresholds, chosen_sets = [], [], {}
    baseline = measures([r["truth"] for r in val], [old_alarm(r) for r in val])
    for mode in MODES:
        Xa, ya, ga = copies.get(mode, (X[:0], y[:0], groups[:0]))
        mode_rows = []
        for leaf in POLICY["min_samples_leaf_grid"]:
            ap = []
            for tr, va in cv:
                select = np.isin(ga, groups[tr])
                assert not np.isin(ga[select], groups[va]).any()
                model = make_model(leaf)
                model.fit(np.concatenate((X[tr], Xa[select])), np.concatenate((y[tr], ya[select])))
                ap.append(float(average_precision_score(y[va], model.predict_proba(X[va])[:, 1])))
            mode_rows.append({"mode": mode, "leaf": leaf, "pair_ap": float(np.mean(ap)),
                              "fold_1": ap[0], "fold_2": ap[1], "fold_3": ap[2],
                              "train_pairs": len(y)+len(ya), "positive_pairs": int(y.sum()+ya.sum())})
        cv_rows.extend(mode_rows)
        best = max(mode_rows, key=lambda row:row["pair_ap"])
        model = make_model(best["leaf"])
        model.fit(np.concatenate((X,Xa)),np.concatenate((y,ya)))
        model.n_jobs=1
        cfg, all_trials = choose_thresholds(model, val, mode, baseline)
        fixed_cfg = {"person_conf": PC, "margin": 0.15, "near_conf": 0.05, "relation_conf": 0.65, "risk_conf": 0.7}
        thresholds.extend(all_trials)
        bundle = {"model": model, "config": cfg, "feature_version": 1}
        joblib.dump(bundle, OUT / f"{mode}.joblib", compress=3)
        if mode == "horizontal_flip":
            joblib.dump(bundle, ARTIFACT, compress=3)
        chosen_sets[mode] = {"grouped_cv": best, "validation": cfg, "model_hash": sha(OUT/f"{mode}.joblib")}
        print(mode, "validation", cfg, flush=True)
    write_table(OUT/"training_runs.csv", cv_rows)
    write_table(OUT/"validation_thresholds.csv", thresholds)
    write_json(OUT/"selection_lock.json", {"policy": POLICY, "baseline_validation": baseline,
        "arms": chosen_sets, "selected_arm":"horizontal_flip", "fixed_cfg":fixed_cfg,
        "augmented_training_sources":len(chosen),"positives":sum(r["truth"] for r in chosen),
        "weights_sha256":sha(ARTIFACT), "split_sha256":{s:sha(CACHE/f"{s}_detections.jsonl") for s in ["train","val"]}})


def evaluate():
    lock = read_json(OUT/"selection_lock.json")
    assert lock["weights_sha256"] == sha(ARTIFACT)
    records = load_split("test")
    fixed = {r["file"] for r in read_json(ROOT/"outputs/實測紀錄/batch_results.json")}
    v2rows = {r["file"]:r for r in read_json(CACHE/"conservative/test_predictions.json")}
    truth = np.asarray([r["truth"] for r in records])
    assert len(records)==3001 and int(truth.sum())==24
    assert all(r["file"] in v2rows and r["truth"]==v2rows[r["file"]]["truth"] for r in records)
    flags = {"v1": np.array([old_alarm(r) for r in records]),
             "v2": np.asarray([v2rows[r["file"]]["optimized"] for r in records])}
    data = {"validation_lock_sha256":sha(OUT/"selection_lock.json"),"historical_regression":True,
            "test_source":"cached frozen detector outputs; source photos never extended into training",
            "full_test":{},"fixed_120":{},"common_threshold_ablation":{}}
    for mode in MODES:
        model_path = OUT/f"{mode}.joblib"
        assert sha(model_path) == lock["arms"][mode]["model_hash"]
        bundle = joblib.load(model_path)
        cfg = bundle["config"]
        sc = scores(records, bundle["model"], sorted({cfg["margin"],lock["fixed_cfg"]["margin"]}))
        flags[mode] = predict(sc, cfg)
        data["common_threshold_ablation"][mode] = measures(truth, predict(sc, lock["fixed_cfg"]))
    mask = np.asarray([r["file"] in fixed for r in records])
    assert int(mask.sum()) == 120
    for key, pred in flags.items():
        data["full_test"][key] = measures(truth, pred)
        data["fixed_120"][key] = measures(truth[mask], pred[mask])
    data["joint_improvement_vs_v1"] = all(data["full_test"]["horizontal_flip"][k] < data["full_test"]["v1"][k] for k in ["FP","FN"])
    data["joint_improvement_vs_v2"] = all(data["full_test"]["horizontal_flip"][k] < data["full_test"]["v2"][k] for k in ["FP","FN"])
    write_json(OUT/"evaluation.json", data)
    write_table(OUT/"test_predictions.csv",[{"file":r["file"],"truth":r["truth"],"fixed_120":int(mask[i]),**{name:int(v[i]) for name,v in flags.items()}} for i,r in enumerate(records)])
    print(json.dumps(data,indent=2))


def flip_preview(images):
    from PIL import Image, ImageDraw, ImageOps

    rows=read_json(OUT/"augmentation_manifest.json")
    row=next(r for r in rows if r["rule4"])
    with Image.open(images/row["source"]) as src:
        source=src.convert("RGB")
    panels=[]
    for im, boxes in ((source.copy(),row["original_risk_boxes"]),(ImageOps.mirror(source),row["flipped_risk_boxes"])):
        draw=ImageDraw.Draw(im)
        for box in boxes:
            draw.rectangle(tuple(box),outline=(240,20,45),width=max(3,round(im.width/220)))
        im.thumbnail((800,600))
        panels.append(im)
    w,h=panels[0].size
    preview=Image.new("RGB",(2*w+8,h),(250,250,250))
    preview.paste(panels[0]);preview.paste(panels[1],(w+8,0))
    preview.save(OUT/"flip_example.jpg",quality=94)
    write_json(OUT/"preview_source.json",{"source":row["source"],"left":"Original train RGB with GT Rule 4",
               "right":"Horizontally reflected train RGB with reflected GT Rule 4"})


def pixel_examples(images, labels=None):
    """Materialize true RGB reflections for exactly the fitted augmentation source IDs."""
    from PIL import Image, ImageOps
    manifest = read_json(OUT/"augmentation_manifest.json")
    output = OUT/"augmented_train"
    for folder in ("images","labels"):
        (output/folder).mkdir(parents=True,exist_ok=True)
    labels = labels or images.parent.parent/"labels"/"train"
    counts = 0
    evidence = []
    for row in manifest:
        path = images/row["source"]
        if not path.is_file():
            continue
        with Image.open(path) as im:
            source = im.convert("RGB")
        w,h=source.size
        assert (w,h)==(row["width"],row["height"])
        reflected=ImageOps.mirror(source)
        assert reflected.getpixel((0,0))==source.getpixel((w-1,0))
        image_out=output/"images"/(path.stem+"_flip.jpg")
        reflected.save(image_out,quality=94)
        source_label=labels/(path.stem+".txt")
        flipped_labels=[]
        risk_xyxy=[]
        for line in source_label.read_text().splitlines():
            cls,x,y,bw,bh=map(float,line.split())
            if int(cls)==1:
                risk_xyxy.append([(1-x-bw/2)*w, (y-bh/2)*h, (1-x+bw/2)*w, (y+bh/2)*h])
            flipped_labels.append(f"{int(cls)} {1-x:.9f} {y:.9f} {bw:.9f} {bh:.9f}")
        assert np.allclose(risk_xyxy,row["flipped_risk_boxes"],atol=0.01),row["source"]
        label_out=output/"labels"/(image_out.stem+".txt")
        label_out.write_text("\n".join(flipped_labels),encoding="utf8")
        evidence.append({"original":row["source"],"original_split":"train","rule4":row["rule4"],
                         "output":image_out.name,"label":label_out.name,"all_boxes":len(flipped_labels),
                         "risk_boxes":len(risk_xyxy),"original_jpeg_sha256":sha(path),
                         "flipped_jpeg_sha256":sha(image_out),"label_sha256":sha(label_out)})
        counts += 1
    write_json(OUT/"pixels.json",{"requested":len(manifest),"image_and_label_pairs_written":counts,
                                  "source":str(images),"checked_rule4_boxes_against_cached_geometry":True})
    if evidence:write_table(OUT/"flipped_images.csv",evidence)
    if counts != len(manifest):raise ValueError(f"Available {counts} of {len(manifest)} source photos")
    flip_preview(images)
    print("Materialized and checked",counts,"image-label pairs.")


def redetect_pairs(images):
    """Frozen YOLO extraction on actual original and reflected training RGB."""
    import platform
    import sklearn
    import torch
    import ultralytics
    from ultralytics import YOLO

    write_json(OUT/"runtime_environment.json", {
        "python": platform.python_version(), "torch": str(torch.__version__),
        "ultralytics": ultralytics.__version__, "sklearn": sklearn.__version__,
        "opencv": cv2.__version__, "joblib": joblib.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",
        "weights_sha256": {name: sha(ROOT/"weights"/name) for name in ("baseline_T2.pt", "yolo11n.pt")},
    })
    records = {r["file"]:r for r in prepare_copies(load_split("train"))}
    detector = YOLO(str(ROOT/"weights/baseline_T2.pt"))
    people = YOLO(str(ROOT/"weights/yolo11n.pt"))
    controls, flips = [], []
    for idx, (file, original) in enumerate(records.items()):
        path = images/file
        frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if frame is None or frame.shape[:2] != (original["h"], original["w"]):
            raise ValueError(f"Training image missing or has a new size: {file}")
        for image, rec, group in ((frame, original, controls), (cv2.flip(frame,1), reflect(original), flips)):
            det = detector.predict(image, imgsz=512, rect=False, conf=.01, max_det=100, verbose=False)[0]
            person = people.predict(image, imgsz=640, rect=True, classes=[0], conf=.10, max_det=100, verbose=False)[0]
            boxes = det.boxes.data.cpu().tolist()
            group.append({**rec, "machines":[b[:5] for b in boxes if int(b[5])==0],
                          "risks":[b[:5] for b in boxes if int(b[5])==1],
                          "people":[b[:5] for b in person.boxes.data.cpu().tolist()]})
        if (idx+1)%20==0:print("Redetected original and mirrored",idx+1,"/",len(records),flush=True)
    write_json(OUT/"original_redetection.json",controls)
    write_json(OUT/"mirror_redetection.json",flips)
    return controls, flips


def recover_source_labels(raw):
    """Read annotations for the preselected train images without decoding RGB columns."""
    import pyarrow.parquet as pq
    from prepare_data import boxes

    requested = {r["source"] for r in read_json(OUT/"augmentation_manifest.json")}
    locations = {}
    with (ROOT/"results/split_manifest.csv").open(encoding="utf-8-sig",newline="") as stream:
        for r in csv.DictReader(stream):
            if r["name"]+".jpg" in requested:
                assert r["split"]=="train"
                locations[(r["source"],str(r["image_id"]))]=r["name"]
    assert len(locations)==len(requested)==74
    labels_dir=OUT/"source_labels"
    labels_dir.mkdir(exist_ok=True)
    found=set()
    columns=["image_id","excavator","rule_4_violation"]
    for filename in sorted({source for source,_ in locations}):
        for batch in pq.ParquetFile(raw/filename).iter_batches(columns=columns,batch_size=128):
            for r in batch.to_pylist():
                stem=locations.get((filename,str(r["image_id"])))
                if stem is None:continue
                assert stem not in found
                words=[" ".join(map(str,box)) for box in boxes(r)]
                (labels_dir/(stem+".txt")).write_text("\n".join(words),encoding="utf-8")
                found.add(stem)
    assert {s+".jpg" for s in found}==requested
    print("Recovered original labels for",len(requested),"train images.")


def retest_pixels(images, policy="horizontal_flip", full_test=False):
    """Feed original test images through the deployment engine using locked settings."""
    from engine import analyze
    from ultralytics import YOLO

    with (OUT/"test_predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        selected = [r for r in csv.DictReader(stream) if full_test or int(r["fixed_120"])]
    count = 3001 if full_test else 120
    assert len(selected)==len({r["file"] for r in selected})==count
    assert sha(ARTIFACT)==read_json(OUT/"selection_lock.json")["weights_sha256"]
    detector = YOLO(str(ROOT/"weights/baseline_T2.pt"))
    people=YOLO(str(ROOT/"weights/yolo11n.pt"))
    path = ARTIFACT if policy == "horizontal_flip" else ROOT/"weights/relation_v2.joblib"
    bundle=joblib.load(path)
    cfg=bundle["config"]
    rows=[]
    wall_start=time.perf_counter()
    for r in selected:
        frame=cv2.imdecode(np.fromfile(images/r["file"],np.uint8),cv2.IMREAD_COLOR)
        if frame is None: raise ValueError("Unreadable image: " + r["file"])
        start=time.perf_counter()
        _,events=analyze(frame, detector, people, margin=cfg["margin"], conf=cfg["risk_conf"],policy=bundle)
        rows.append({"file":r["file"],"truth":int(r["truth"]),"cached":int(r[policy]),
                     "actual":int(bool(events)),"event_types":"|".join(e["type"] for e in events),
                     "milliseconds_including_first_load":round((time.perf_counter()-start)*1000,1)})
        if full_test and len(rows)%250==0:
            print(f"Replayed {len(rows)}/{count} original photos",flush=True)
    elapsed=time.perf_counter()-wall_start
    stem = f"runtime_{count}" if policy == "horizontal_flip" else f"runtime_{count}_v2"
    write_table(OUT/(stem+".csv"),rows)
    result={"images":len(rows),"policy":policy,"weights_sha256":sha(path),"config":cfg,
            "wall_seconds_including_read_and_inference":round(elapsed,2),
            "median_inference_ms":float(np.median([r["milliseconds_including_first_load"] for r in rows])),
            "cache_agreement":sum(r["actual"]==r["cached"] for r in rows),
            "cache_disagreements":[r for r in rows if r["actual"]!=r["cached"]],
            "cache_metrics":measures([r["truth"] for r in rows],[r["cached"] for r in rows]),
            "runtime_metrics":measures([r["truth"] for r in rows],[r["actual"] for r in rows])}
    write_json(OUT/(stem+".json"),result)
    print(json.dumps(result))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["train","evaluate","pixels","labels","preview","rgb-train","rgb-evaluate","rgb-retest","rgb-retest-all"])
    parser.add_argument("--images",type=Path,default=ROOT/"data/yolo/images/train")
    parser.add_argument("--labels",type=Path)
    parser.add_argument("--raw",type=Path,default=ROOT/"data/raw")
    parser.add_argument("--runtime-policy",choices=["horizontal_flip","v2"],default="horizontal_flip")
    args=parser.parse_args()
    if args.stage.startswith("rgb-"):
        OUT=OUT/"rgb"
        OUT.mkdir(exist_ok=True, parents=True)
        ARTIFACT=ROOT/"weights/v3_relation_pixels.joblib"
        POLICY={**POLICY, "variant":"redetect saved-source RGB and real in-memory pixel reflections with same frozen detectors and ground-truth transform",
                "development_scope":"protocol specified after geometry-only trial; reused historical test for final regression only"}
    if args.stage=="train":train_model()
    elif args.stage=="rgb-train":
        train_model(redetect_pairs(args.images))
    elif args.stage=="labels":recover_source_labels(args.raw)
    elif args.stage=="preview":flip_preview(args.images)
    elif args.stage in ("rgb-retest","rgb-retest-all"):
        retest_pixels(ROOT/"data/yolo/images/test",args.runtime_policy,full_test=args.stage=="rgb-retest-all")
    elif args.stage=="pixels":pixel_examples(args.images,args.labels)
    else:evaluate()
