"""Thread-safe browser video processing without Streamlit calls in callbacks."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import queue
import threading
import time

import av
import numpy as np

from v3_notify import publish
from v3_pipeline import EpisodeSender, ROOT, alerts


class _DeliveryCancelled(Exception):
    pass


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


class CameraSession:
    """A per-browser session; callbacks enqueue only the newest frame.

    ``evaluate(image_bgr)`` must return ``(marked_bgr, events, distances)``.
    The caller owns any model lock. No raw/marked images are saved to disk.
    ``finish()`` never waits for inference or HTTP delivery. A delivery already
    in progress cannot be retracted; no new delivery is admitted after finish.
    A finished object is not reusable: create a new CameraSession for a restart.
    """

    def __init__(self, evaluate, *, enabled=False, notify=True,
                 source="瀏覽器筆電鏡頭", interval=.5, output_dir=None,
                 configuration=None, publish_event=None):
        if not callable(evaluate):
            raise TypeError("evaluate must be callable")
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._queue = queue.Queue(maxsize=1)
        self._worker = None
        self._evaluate = evaluate
        self._enabled = bool(enabled)
        self._notify = bool(notify)
        self._interval = self._validate_interval(interval)
        self._configuration = self._validate_configuration(configuration or {})
        self._generation = 0
        self._delivery_generation = None
        self._publish_event = publish_event or publish
        self.source = str(source).strip()[:180] or "瀏覽器筆電鏡頭"
        self._sender = EpisodeSender(self.source, publish_event=self._guarded_publish)
        self.run_id = self._sender.run_id
        self.record_path = Path(output_dir or ROOT / "outputs/browser_camera") / f"{self.run_id}.json"
        self._created_at = _now()
        self._started = None
        self._started_at = None
        self._completed_at = None
        self._state = "detecting" if self._enabled else "preview"
        self._frames_received = 0
        self._frames_analyzed = 0
        self._frames_dropped = 0
        self._last_frame_seconds = None
        self._last_inference_ms = None
        self._last_risk = None
        self._marked = None
        self._observations = []
        self._transmissions = []
        self._errors = []

    @staticmethod
    def _validate_interval(interval):
        interval = float(interval)
        if not np.isfinite(interval) or not 0 < interval <= 10:
            raise ValueError("interval must be greater than zero and at most 10 seconds")
        return interval

    @staticmethod
    def _validate_configuration(configuration):
        # Metadata must remain serializable when a session ends asynchronously.
        return json.loads(json.dumps(configuration, default=_json_default, allow_nan=False))

    def configure(self, evaluate=None, notify=None, interval=None, configuration=None, *, enabled=None):
        interval = self._validate_interval(interval) if interval is not None else None
        configuration = self._validate_configuration(configuration) if configuration is not None else None
        if evaluate is not None and not callable(evaluate):
            raise TypeError("evaluate must be callable")
        with self._lock:
            if self._stop.is_set():
                return
            changes = (enabled is not None and bool(enabled) != self._enabled,
                       notify is not None and bool(notify) != self._notify,
                       interval is not None and interval != self._interval,
                       configuration is not None and configuration != self._configuration)
            if evaluate is not None:
                self._evaluate = evaluate
            if enabled is not None:
                self._enabled = bool(enabled)
            if notify is not None:
                self._notify = bool(notify)
            if interval is not None:
                self._interval = interval
            if configuration is not None:
                self._configuration = configuration
            if any(changes):
                self._generation += 1
                self._marked = None
                self._last_risk = None
                self._clear_pending_locked()
            self._state = "detecting" if self._enabled else "preview"

    def _clear_pending_locked(self):
        try:
            self._queue.get_nowait()
            self._frames_dropped += 1
        except queue.Empty:
            pass

    def _error(self, stage, exc):
        with self._lock:
            self._errors.append({"stage": stage, "type": type(exc).__name__,
                                 "message": str(exc), "at": _now()})

    def video_frame_callback(self, frame):
        with self._lock:
            if self._stop.is_set():
                return frame
            if self._started is None:
                self._started = time.monotonic()
                self._started_at = _now()
            self._frames_received += 1
            if not self._enabled:
                return frame
        try:
            image = frame.to_ndarray(format="bgr24")
            with self._lock:
                if self._stop.is_set() or not self._enabled:
                    return frame
                job = {"image": image.copy(), "seconds": time.monotonic() - self._started,
                       "generation": self._generation, "evaluate": self._evaluate,
                       "notify": self._notify, "interval": self._interval,
                       "configuration": deepcopy(self._configuration)}
                self._clear_pending_locked()
                self._queue.put_nowait(job)
                if self._worker is None:
                    self._worker = threading.Thread(target=self._run, daemon=True,
                                                    name=f"browser-camera-{self.run_id[:8]}")
                    self._worker.start()
                marked = self._marked.copy() if self._marked is not None else None
            if marked is None or marked.shape != image.shape:
                return frame
            result = av.VideoFrame.from_ndarray(marked, format="bgr24")
            result.pts = frame.pts
            if frame.time_base is not None:
                result.time_base = frame.time_base
            return result
        except Exception as exc:
            self._error("frame_callback", exc)
            return frame

    def _guarded_publish(self, *args, **kwargs):
        # Reserve a delivery while holding the state lock, then perform network
        # I/O outside it so finish() remains independent of network latency.
        with self._lock:
            if self._stop.is_set() or self._delivery_generation != self._generation:
                raise _DeliveryCancelled()
        return self._publish_event(*args, **kwargs)

    def _run(self):
        last_start = float("-inf")
        try:
            while not self._stop.is_set():
                try:
                    job = self._queue.get(timeout=.1)
                except queue.Empty:
                    continue
                delay = max(0., last_start + job["interval"] - time.monotonic())
                if self._stop.wait(delay):
                    break
                # Frames arriving during the rate-limit wait supersede the old one.
                with self._lock:
                    try:
                        newer = self._queue.get_nowait()
                        self._frames_dropped += 1
                        job = newer
                    except queue.Empty:
                        pass
                    if (self._stop.is_set() or not self._enabled or
                            job["generation"] != self._generation):
                        continue
                last_start = time.monotonic()
                try:
                    marked, events, distances = job["evaluate"](job["image"])
                    marked = np.asarray(marked)
                    if marked.dtype != np.uint8 or marked.shape != job["image"].shape:
                        raise ValueError("evaluate must return a uint8 BGR image with the input shape")
                    observed = {"seconds": round(job["seconds"], 3), "risk": bool(events),
                                "events": events, "pairs": distances}
                    # Validate/copy metadata before publishing or exposing it.
                    observed = self._validate_configuration(observed)
                except Exception as exc:
                    self._error("inference", exc)
                    continue
                with self._lock:
                    if (self._stop.is_set() or not self._enabled or
                            job["generation"] != self._generation):
                        continue
                    self._frames_analyzed += 1
                    self._last_frame_seconds = observed["seconds"]
                    self._last_risk = observed["risk"]
                    self._last_inference_ms = round((time.monotonic() - last_start) * 1000, 1)
                    self._marked = marked.copy()
                    self._observations.append(observed)
                    self._delivery_generation = job["generation"]
                if job["notify"]:
                    try:
                        self._sender.update(alerts(events, bool(job["configuration"].get("send_distance", False))),
                                            observed["seconds"])
                    except _DeliveryCancelled:
                        pass
                    except Exception as exc:
                        self._error("notification", exc)
                    finally:
                        with self._lock:
                            self._transmissions = deepcopy(self._sender.history)
        except Exception as exc:
            self._error("worker", exc)
        finally:
            self._stop.set()
            self._persist()

    def finish(self):
        """Signal stop without joining inference/network work or clearing alerts."""
        with self._lock:
            if self._stop.is_set():
                return
            self._stop.set()
            self._enabled = False
            self._state = "stopping"
            self._marked = None
            self._clear_pending_locked()
            if self._worker is None:
                self._worker = threading.Thread(target=self._persist, daemon=True,
                                                name=f"browser-camera-finalize-{self.run_id[:8]}")
                self._worker.start()

    def _persist(self):
        with self._lock:
            self._completed_at = _now()
            self._state = "stopped"
            data = self.snapshot()
        data.update(schema="construction.browser-camera.v1", input_kind="browser_camera",
                    started_at=self._started_at)
        try:
            self.record_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.record_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                            default=_json_default, allow_nan=False), encoding="utf-8")
            temporary.replace(self.record_path)
        except Exception as exc:
            self._error("record", exc)
            with self._lock:
                self._state = "error"

    def snapshot(self):
        with self._lock:
            return {"state": self._state, "enabled": self._enabled, "notify": self._notify,
                    "run_id": self.run_id, "source": self.source,
                    "frames_received": self._frames_received,
                    "frames_analyzed": self._frames_analyzed,
                    "frames_dropped": self._frames_dropped,
                    "last_frame_seconds": self._last_frame_seconds,
                    "last_risk": self._last_risk,
                    "last_inference_ms": self._last_inference_ms,
                    "observations": deepcopy(self._observations),
                    "transmissions": deepcopy(self._transmissions),
                    "errors": deepcopy(self._errors),
                    "configuration": deepcopy(self._configuration),
                    "record_path": str(self.record_path), "created_at": self._created_at,
                    "started_at": self._started_at, "completed_at": self._completed_at}
