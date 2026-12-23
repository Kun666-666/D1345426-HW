"""Loopback-only notification receiver, SQLite incident store and publisher."""
import argparse
import json
import math
import os
import re
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import closing
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib import error, parse, request

ROOT = Path(__file__).resolve().parent
PORT = int(os.environ.get("CONSTRUCTION_NOTIFY_PORT", "8519"))
DASHBOARD_URL = f"http://127.0.0.1:{PORT}/"
DATABASE = ROOT / "outputs" / "v3_notifications" / "incidents.sqlite3"
SERVICE = "construction-safety-notify-v3"
CLEAR_SECONDS = 2.0
_launcher_lock = threading.Lock()


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _text(name, value, limit):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"{name} 需為 1–{limit} 個字元")
    return value.strip()


def _number(name, value, maximum=None):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 格式錯誤")
    if not math.isfinite(value) or value < 0 or (maximum is not None and value > maximum):
        raise ValueError(f"{name} 超出範圍")
    return float(value)


def _validate(data):
    if not isinstance(data, dict):
        raise ValueError("請提供 JSON 物件")
    source = _text("source_id", data.get("source_id"), 180)
    category = _text("category", data.get("category"), 100)
    run = _text("run_id", data.get("run_id") or "local", 100)
    active = data.get("active", True)
    if not isinstance(active, bool):
        raise ValueError("active 格式錯誤")
    message = _text("message", data.get("message"), 500) if active else ""
    return source, category, run, message, active, _number("frame_seconds", data.get("frame_seconds")), _number("confidence", data.get("confidence"), 1)


class IncidentStore:
    def __init__(self, db_path):
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS incidents (
                    id INTEGER PRIMARY KEY, source_id TEXT NOT NULL, category TEXT NOT NULL,
                    run_id TEXT NOT NULL, message TEXT NOT NULL, first_seen TEXT NOT NULL,
                    last_seen TEXT NOT NULL, first_second REAL, last_second REAL,
                    confidence REAL, samples INTEGER NOT NULL, acknowledged_at TEXT
                );
                CREATE INDEX IF NOT EXISTS incident_ack ON incidents(acknowledged_at,id);
                CREATE TABLE IF NOT EXISTS tracks (
                    source_id TEXT NOT NULL, category TEXT NOT NULL, run_id TEXT NOT NULL,
                    incident_id INTEGER REFERENCES incidents(id), last_tick REAL NOT NULL,
                    clear_since REAL, PRIMARY KEY(source_id,category,run_id)
                );
            """)

    def connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        return db

    def receive(self, data):
        source, category, run, message, active, media_time, confidence = _validate(data)
        utc = utc_now()
        observed = _number("observed_at", data.get("observed_at"))
        tick = (time.time() if observed is None else observed) if media_time is None else media_time
        key = (source, category, run)
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            track = db.execute("SELECT * FROM tracks WHERE source_id=? AND category=? AND run_id=?", key).fetchone()
            old_id = track["incident_id"] if track else None
            if track and tick <= track["last_tick"]:
                return {"id": old_id, "created": False, "status": "already_processed"}
            clear_since = track["clear_since"] if track else None
            if not active:
                if not track:
                    return {"id": None, "created": False, "status": "clear"}
                db.execute("UPDATE tracks SET clear_since=COALESCE(clear_since,?),last_tick=? WHERE source_id=? AND category=? AND run_id=?", (tick, tick, *key))
                return {"id": old_id, "created": False, "status": "clear"}

            new_incident = not track or (clear_since is not None and tick - clear_since >= CLEAR_SECONDS)
            if new_incident:
                cursor = db.execute("""INSERT INTO incidents
                    (source_id,category,run_id,message,first_seen,last_seen,first_second,last_second,confidence,samples)
                    VALUES(?,?,?,?,?,?,?,?,?,1)""", (*key, message, utc, utc, media_time, media_time, confidence))
                incident_id = cursor.lastrowid
            else:
                incident_id = old_id
                db.execute("""UPDATE incidents SET last_seen=?,last_second=?,samples=samples+1,
                    confidence=CASE WHEN confidence IS NULL THEN ? WHEN ? > confidence THEN ? ELSE confidence END
                    WHERE id=?""", (utc, media_time, confidence, confidence, confidence, incident_id))
            db.execute("""INSERT INTO tracks(source_id,category,run_id,incident_id,last_tick,clear_since)
                VALUES (?,?,?,?,?,NULL) ON CONFLICT(source_id,category,run_id) DO UPDATE SET
                incident_id=excluded.incident_id,last_tick=excluded.last_tick,clear_since=NULL""", (*key, incident_id, tick))
            return {"id": incident_id, "created": new_incident, "status": "created" if new_incident else "continued"}

    def list(self, pending_only=False, before=None):
        where = []
        args = []
        if pending_only:
            where.append("acknowledged_at IS NULL")
        if before is not None:
            where.append("id < ?")
            args.append(before)
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        with closing(self.connect()) as db, db:
            db.execute("BEGIN")
            rows = db.execute("SELECT * FROM incidents" + clause + " ORDER BY id DESC LIMIT 51", args).fetchall()
            pending = db.execute("SELECT COUNT(*) FROM incidents WHERE acknowledged_at IS NULL").fetchone()[0]
            newest = db.execute("SELECT COALESCE(MAX(id),0) FROM incidents").fetchone()[0]
        return {"items": [dict(r) for r in rows[:50]], "more": len(rows) > 50, "pending": pending, "newest": newest}

    def acknowledge(self, incident_id):
        with closing(self.connect()) as db, db:
            cursor = db.execute("UPDATE incidents SET acknowledged_at=COALESCE(acknowledged_at,?) WHERE id=?", (utc_now(), incident_id))
            if not cursor.rowcount:
                return None
            return dict(db.execute("SELECT id,acknowledged_at FROM incidents WHERE id=?", (incident_id,)).fetchone())

    def integration_payload(self, incident_id):
        with closing(self.connect()) as db:
            row = db.execute("SELECT * FROM incidents WHERE id=?", (incident_id,)).fetchone()
        if row is None:
            return None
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


class NotifyHandler(BaseHTTPRequestHandler):
    server_version = "ConstructionNotify/3"

    def log_message(self, format, *args):
        pass

    def reply(self, status, value, mime="application/json; charset=utf-8"):
        content = json.dumps(value, ensure_ascii=False).encode() if mime.startswith("application/json") else value
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(content)

    def local_host(self):
        port = self.server.server_port
        valid = {f"127.0.0.1:{port}", f"localhost:{port}"}
        return self.headers.get("Host") in valid and self.headers.get("Origin") in ({None} | {"http://" + host for host in valid})

    def do_GET(self):
        if not self.local_host():
            return self.reply(403, {"error": "local access only"})
        url = parse.urlsplit(self.path)
        if url.path == "/api/health":
            return self.reply(200, {"service": SERVICE, "clear_seconds": CLEAR_SECONDS, "observed_at_retry": True})
        if url.path == "/api/events":
            query = parse.parse_qs(url.query)
            try:
                before = int(query["before"][0]) if "before" in query else None
            except ValueError:
                return self.reply(400, {"error": "before 格式錯誤"})
            return self.reply(200, self.server.store.list(query.get("pending") == ["1"], before))
        integration = re.fullmatch(r"/api/events/([1-9]\d{0,17})/integration", url.path)
        if integration:
            payload = self.server.store.integration_payload(int(integration[1]))
            return self.reply(200 if payload else 404, payload or {"error": "無此事件"})
        assets = {"/": ("v3_notify_dashboard.html", "text/html; charset=utf-8"), "/dashboard.js": ("v3_notify_dashboard.js", "text/javascript; charset=utf-8")}
        if url.path in assets:
            name, mime = assets[url.path]
            return self.reply(200, (ROOT / name).read_bytes(), mime)
        self.reply(404, {"error": "找不到資源"})

    def do_POST(self):
        if not self.local_host():
            return self.reply(403, {"error": "local access only"})
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, {"error": "需要 JSON"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 8192:
                return self.reply(413, {"error": "請求大小不符"})
            data = json.loads(self.rfile.read(length))
            path = parse.urlsplit(self.path).path
            if path == "/api/events":
                result = self.server.store.receive(data)
                return self.reply(201 if result["created"] else 200, result)
            ack = re.fullmatch(r"/api/events/([1-9]\d{0,17})/ack", path)
            if ack:
                result = self.server.store.acknowledge(int(ack[1]))
                return self.reply(200 if result else 404, result or {"error": "無此事件"})
            self.reply(404, {"error": "找不到資源"})
        except (ValueError, UnicodeError):
            self.reply(400, {"error": "事件或 JSON 格式錯誤"})
        except (sqlite3.Error, OSError):
            self.reply(503, {"error": "值班台儲存失敗"})


def make_server(port=PORT, db_path=DATABASE):
    server = ThreadingHTTPServer(("127.0.0.1", port), NotifyHandler)
    try:
        server.store = IncidentStore(db_path)
    except Exception:
        server.server_close()
        raise
    return server


def _http(endpoint, payload=None, base_url=DASHBOARD_URL, timeout=3):
    body = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None
    req = request.Request(base_url + endpoint, data=body, headers={"Content-Type": "application/json"})
    with request.build_opener(request.ProxyHandler({})).open(req, timeout=timeout) as resp:
        return json.load(resp)


def ensure_server():
    """Start the local listener if needed. Refuse a port serving another application."""
    with _launcher_lock:
        try:
            if _http("api/health", timeout=1).get("service") == SERVICE:
                return DASHBOARD_URL
            raise RuntimeError(f"{PORT} 已由其他服務使用")
        except error.HTTPError as exc:
            raise RuntimeError(f"{PORT} 已由其他服務使用") from exc
        except error.URLError as exc:
            if not isinstance(exc.reason, (ConnectionRefusedError, TimeoutError)):
                raise RuntimeError(f"無法連線至本機值班台 {PORT}") from exc
            if isinstance(exc.reason, TimeoutError):
                try:
                    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                        probe.bind(("127.0.0.1", PORT))
                except OSError as unavailable:
                    raise RuntimeError(f"{PORT} 已被使用且通知服務未回應") from unavailable
        except (ValueError, AttributeError, socket.timeout) as exc:
            raise RuntimeError(f"{PORT} 回應不符合通知服務") from exc
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        subprocess.Popen([sys.executable, str(Path(__file__).resolve())], cwd=ROOT,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=flags, start_new_session=os.name != "nt")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                if _http("api/health", timeout=0.5).get("service") == SERVICE:
                    return DASHBOARD_URL
            except (OSError, ValueError):
                time.sleep(.1)
        raise RuntimeError(f"值班台啟動失敗，請檢查 {PORT} 埠及資料夾寫入權限")


def publish(source_id, category, message, *, frame_seconds=None, confidence=None, run_id=None, active=True):
    """Post a positive observation or clear signal; caller handles delivery failures."""
    payload = dict(source_id=source_id, category=category, message=message, frame_seconds=frame_seconds,
                   confidence=confidence, run_id=run_id, active=active, observed_at=time.time())
    _validate(payload)
    ensure_server()
    for attempt in range(3):
        try:
            return _http("api/events", payload)
        except error.HTTPError as exc:
            if exc.code < 500 or attempt == 2:
                raise
        except (error.URLError, TimeoutError, ConnectionError):
            if attempt == 2:
                raise
        time.sleep(.25 * (attempt + 1))


def main():
    parser = argparse.ArgumentParser(description="工地告警本機值班台")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--db", type=Path, default=DATABASE)
    args = parser.parse_args()
    with make_server(args.port, args.db) as server:
        print(f"Notification receiver http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
