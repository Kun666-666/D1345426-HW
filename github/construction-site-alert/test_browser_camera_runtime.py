import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import av
import numpy as np

from browser_camera_runtime import CameraSession


def frame(value=0):
    return av.VideoFrame.from_ndarray(np.full((12, 16, 3), value, np.uint8), format="bgr24")


def wait_for(predicate, seconds=3):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.01)
    raise AssertionError("Timed out waiting for asynchronous result")


class CameraRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.sessions = []

    def tearDown(self):
        for session in self.sessions:
            session.finish()
        for session in self.sessions:
            wait_for(lambda: session.record_path.exists())
        self.directory.cleanup()

    def make(self, evaluate, **options):
        session = CameraSession(evaluate, interval=.01, output_dir=self.directory.name, **options)
        self.sessions.append(session)
        return session

    def test_preview_is_raw_and_worker_is_lazy(self):
        calls = []
        session = self.make(lambda image: calls.append(image))
        incoming = frame()
        self.assertIs(session.video_frame_callback(incoming), incoming)
        self.assertIsNone(session._worker)
        self.assertEqual(calls, [])
        session.finish()
        session.finish()
        wait_for(lambda: session.record_path.exists())
        record = json.loads(session.record_path.read_text(encoding="utf-8"))
        self.assertEqual(record["input_kind"], "browser_camera")
        self.assertEqual(record["frames_analyzed"], 0)
        self.assertEqual(list(Path(self.directory.name).glob("*")), [session.record_path])

    def test_finish_does_not_wait_for_inference_and_never_sends_after_stop(self):
        entered, release = threading.Event(), threading.Event()
        deliveries = []
        def evaluate(image):
            entered.set()
            release.wait(2)
            return image, [{"type": "risk_person"}], []
        session = self.make(evaluate, enabled=True, publish_event=lambda *a, **kw: deliveries.append(kw))
        session.video_frame_callback(frame())
        self.assertTrue(entered.wait(2))
        start = time.monotonic()
        session.finish()
        self.assertLess(time.monotonic() - start, .1)
        release.set()
        wait_for(lambda: session.record_path.exists())
        self.assertEqual(deliveries, [])
        self.assertEqual(session.snapshot()["frames_analyzed"], 0)

    def test_queue_only_processes_latest_pending_frame(self):
        entered, release = threading.Event(), threading.Event()
        processed = []
        def evaluate(image):
            processed.append(int(image[0, 0, 0]))
            if len(processed) == 1:
                entered.set()
                release.wait(2)
            return image, [], []
        session = self.make(evaluate, enabled=True, notify=False)
        session.video_frame_callback(frame(1))
        self.assertTrue(entered.wait(2))
        for value in range(2, 30):
            session.video_frame_callback(frame(value))
        self.assertEqual(session._queue.maxsize, 1)
        release.set()
        wait_for(lambda: session.snapshot()["frames_analyzed"] >= 2)
        session.finish()
        self.assertEqual(processed, [1, 29])
        self.assertGreater(session.snapshot()["frames_dropped"], 0)

    def test_changed_configuration_suppresses_old_inference_and_notifications(self):
        entered, release = threading.Event(), threading.Event()
        deliveries = []
        def evaluate(image):
            entered.set(); release.wait(2)
            return image, [{"type": "risk_person"}], []
        session = self.make(evaluate, enabled=True, publish_event=lambda *a, **kw: deliveries.append(kw))
        session.video_frame_callback(frame())
        self.assertTrue(entered.wait(2))
        session.configure(enabled=False, configuration={"model": "new"})
        release.set()
        time.sleep(.05)
        self.assertEqual(session.snapshot()["frames_analyzed"], 0)
        self.assertEqual(session.snapshot()["state"], "preview")
        self.assertEqual(deliveries, [])

    def test_event_transitions_use_sender_and_stop_does_not_mean_safe(self):
        deliveries = []
        def post(source, category, message, **kwargs):
            deliveries.append((source, category, kwargs))
            return {"id": 1, "created": True, "status": "created"}
        def evaluate(image):
            return image, [{"type": "risk_person"}], []
        session = self.make(evaluate, enabled=True, publish_event=post)
        session.video_frame_callback(frame())
        wait_for(lambda: len(session.snapshot()["transmissions"]) == 1)
        session.finish()
        wait_for(lambda: session.record_path.exists())
        self.assertEqual(len(deliveries), 1)
        self.assertTrue(deliveries[0][2]["active"])
        self.assertEqual(deliveries[0][1], "model_alert")
        self.assertTrue(session.snapshot()["last_risk"])
        self.assertTrue(session.snapshot()["observations"][0]["risk"])

    def test_same_configuration_rerun_does_not_discard_inflight_result(self):
        entered, release = threading.Event(), threading.Event()
        def evaluate(image):
            entered.set(); release.wait(2)
            return image, [], []
        session = self.make(evaluate, enabled=True, notify=False, configuration={"model": "V4"})
        session.video_frame_callback(frame())
        self.assertTrue(entered.wait(2))
        session.configure(evaluate=lambda image: (image, [], []), configuration={"model": "V4"})
        release.set()
        wait_for(lambda: session.snapshot()["frames_analyzed"] == 1)
        self.assertFalse(session.snapshot()["last_risk"])

    def test_clock_starts_at_first_frame_not_while_waiting_for_permission(self):
        clock = [100.]
        with patch("browser_camera_runtime.time", SimpleNamespace(monotonic=lambda: clock[0])):
            session = self.make(lambda image: (image, [], []), enabled=True, notify=False)
            self.assertIsNone(session.snapshot()["started_at"])
            clock[0] = 500.  # Waiting on permission or the Start button is excluded.
            session.video_frame_callback(frame())
            wait_for(lambda: session.snapshot()["frames_analyzed"] == 1)
            self.assertAlmostEqual(session.snapshot()["observations"][0]["seconds"], 0., places=3)
            self.assertIsNotNone(session.snapshot()["started_at"])
            session.finish()
            wait_for(lambda: session.record_path.exists())

    def test_switching_preview_to_detection_preserves_camera_timeline(self):
        clock = [100.]
        with patch("browser_camera_runtime.time", SimpleNamespace(monotonic=lambda: clock[0])):
            session = self.make(lambda image: (image, [], []), enabled=False, notify=False)
            clock[0] = 500.
            session.video_frame_callback(frame())
            started_at = session.snapshot()["started_at"]
            clock[0] = 502.5
            session.configure(enabled=True)
            session.video_frame_callback(frame())
            wait_for(lambda: session.snapshot()["frames_analyzed"] == 1)
            self.assertEqual(session.snapshot()["observations"][0]["seconds"], 2.5)
            self.assertEqual(session.snapshot()["started_at"], started_at)
            session.finish()
            wait_for(lambda: session.record_path.exists())

    def test_errors_are_visible_and_saved_without_camera_images(self):
        def fail(image):
            raise RuntimeError("model unavailable")
        session = self.make(fail, enabled=True)
        session.video_frame_callback(frame())
        wait_for(lambda: session.snapshot()["errors"])
        session.finish()
        wait_for(lambda: session.record_path.exists())
        record = json.loads(session.record_path.read_text(encoding="utf-8"))
        self.assertEqual(record["errors"][0]["stage"], "inference")
        self.assertIn("model unavailable", record["errors"][0]["message"])
        self.assertFalse(any(Path(self.directory.name).glob("*.jpg")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
