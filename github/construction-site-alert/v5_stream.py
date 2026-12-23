"""Use the same V4 frame engine for a video file or a server-connected camera."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time

import cv2
from ultralytics import YOLO

from v3_pipeline import EpisodeSender, ROOT, V4_OPTION, alerts, inspect_frame, read_policy
from v3_notify import ensure_server

OUTPUT = ROOT / "outputs" / "continuous"
MODELS = {"V4": V4_OPTION, "V4A": "V4A 資料擴增實驗版"}


def run(source, seconds, interval, version, send_alerts):
    if send_alerts:
        dashboard = ensure_server()
        print(f"值班台已就緒：{dashboard}（可在瀏覽器開啟）", flush=True)
    print("正在載入模型，完成後開始讀取影像……", flush=True)
    model_name = MODELS[version]
    policy = read_policy(model_name)
    detector = YOLO(str(ROOT / "weights/best.pt"))
    people = YOLO(str(ROOT / "weights/yolo11n.pt"))
    is_camera = source.isdecimal()
    capture = cv2.VideoCapture(int(source) if is_camera else source)
    if not capture.isOpened():
        raise ValueError("無法開啟影像來源，請確認影片路徑或伺服器鏡頭編號。")
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not is_camera and (fps <= 0 or fps > 240):
        capture.release()
        raise ValueError("影片缺少有效的每秒影格數。")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sender = EpisodeSender(f"camera:{source}" if is_camera else Path(source).name)
    report = {
        "source": source,
        "input_kind": "server_camera" if is_camera else "recorded_video",
        "version": model_name,
        "sample_interval_seconds": interval,
        "notification_enabled": send_alerts,
        "run_id": sender.run_id,
        "observations": [],
        "delivery_errors": [],
    }
    movie = OUTPUT / f"{sender.run_id}.mp4"
    log = OUTPUT / f"{sender.run_id}.json"
    writer = None
    frame_number = 0
    next_sample = 0.0
    start = time.monotonic()
    print(f"開始分析：{seconds:g} 秒；取樣間隔設定 {interval:g} 秒。", flush=True)
    if is_camera:
        print("目前以命令視窗顯示狀態，結束後保存標記影片與 JSON。", flush=True)
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            elapsed = time.monotonic() - start if is_camera else frame_number / fps
            frame_number += 1
            if elapsed >= seconds:
                break
            if elapsed + 1e-6 < next_sample:
                continue
            next_sample = elapsed + interval
            marked, events, _ = inspect_frame(
                frame, detector, people, policy, {"mode": "off"}
            )
            if writer is None:
                height, width = marked.shape[:2]
                writer = cv2.VideoWriter(
                    str(movie), cv2.VideoWriter_fourcc(*"mp4v"), 1 / interval, (width, height)
                )
                if not writer.isOpened():
                    raise OSError("無法建立標記影片。")
            writer.write(marked)
            if send_alerts:
                try:
                    sender.update(alerts(events, False), round(elapsed, 3))
                except (OSError, RuntimeError, ValueError) as exc:
                    report["delivery_errors"].append(str(exc))
            report["observations"].append(
                {"second": round(elapsed, 3), "risk": bool(events),
                 "event_types": sorted({event["type"] for event in events})}
            )
            print(f"{elapsed:.1f}s　{'告警' if events else '正常'}", flush=True)
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        report["transmissions"] = sender.history
        report["completed_at"] = datetime.now().astimezone().isoformat()
        report["marked_video"] = str(movie)
        log.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not report["observations"]:
        raise ValueError("沒有可分析的影格。")
    print(f"結果影片 {movie}\n事件紀錄 {log}", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="V4 影片或伺服器鏡頭連續告警")
    parser.add_argument("--source", required=True, help="影片路徑，或伺服器上的 USB 鏡頭編號，例如 0")
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--model", choices=MODELS, default="V4")
    parser.add_argument("--no-notify", action="store_true")
    args = parser.parse_args()
    if args.seconds <= 0 or not 0.1 <= args.interval <= 10:
        parser.error("分析秒數必須大於 0，取樣間隔須介於 0.1 到 10 秒。")
    run(args.source, args.seconds, args.interval, args.model, not args.no_notify)
