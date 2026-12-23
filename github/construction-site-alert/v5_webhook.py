"""Forward recorded workstation incidents to a user-configured webhook."""
import argparse
import json
from pathlib import Path
import sqlite3
import time
from urllib import request

from v3_notify import DATABASE

STATE = Path(__file__).resolve().parent / "outputs/continuous/webhook_checkpoint.json"


def envelope(row):
    return {
        "schema": "construction.alert.v1",
        "event_id": row["id"],
        "event_type": row["category"],
        "source_id": row["source_id"],
        "run_id": row["run_id"],
        "message": row["message"],
        "occurred_at": row["first_seen"],
        "video_second": row["first_second"],
        "confidence": row["confidence"],
        "acknowledged_at": row["acknowledged_at"],
    }


def rows_after(last_id):
    with sqlite3.connect(DATABASE) as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute(
            "SELECT * FROM incidents WHERE id>? ORDER BY id LIMIT 100", (last_id,)
        )]


def dispatch(url, last_id, preview=False):
    rows = rows_after(last_id)
    for row in rows:
        data = envelope(row)
        if preview:
            print(json.dumps(data, ensure_ascii=False), flush=True)
        else:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            send = request.Request(
                url, body, {"Content-Type": "application/json",
                            "Idempotency-Key": str(row["run_id"]) + ":" + str(row["id"])},
                method="POST"
            )
            with request.urlopen(send, timeout=5) as response:
                if response.status < 200 or response.status >= 300:
                    raise RuntimeError(f"推播接收端回覆 {response.status}")
            STATE.parent.mkdir(parents=True, exist_ok=True)
            temporary = STATE.with_suffix(".building")
            temporary.write_text(json.dumps({"last_event_id": row["id"]}), encoding="utf-8")
            temporary.replace(STATE)
            print(f"事件 {row['id']} 已交給外部接收端", flush=True)
        last_id = row["id"]
    return last_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="查看或轉送工作站事件")
    parser.add_argument("--url", help="使用者指定的接收端 HTTPS webhook URL")
    parser.add_argument("--watch", action="store_true", help="持續監看新事件")
    parser.add_argument("--after-id", type=int, default=None)
    options = parser.parse_args()
    if options.url and not options.url.startswith("https://"):
        parser.error("外部接收端請使用 HTTPS。")
    if options.url and options.after_id is not None:
        parser.error("送出模式使用自動檢查點，避免從自訂編號重複傳送。")
    last_id = options.after_id if options.after_id is not None else (
        json.loads(STATE.read_text(encoding="utf-8"))["last_event_id"] if options.url and STATE.exists() else 0
    )
    while True:
        last_id = dispatch(options.url, last_id, preview=not options.url)
        if not options.watch:
            break
        time.sleep(2)
