import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
os.environ['CONSTRUCTION_NOTIFY_PORT'] = '8519'
os.environ['CONSTRUCTION_DEMO_TRACK'] = 'V4'

from streamlit.testing.v1 import AppTest


class CameraUI(unittest.TestCase):
    def test_upload_camera_switch_and_live_controls(self):
        # Keep browser media negotiation outside AppTest; real media is checked in the browser.
        with patch('browser_camera_ui.webrtc_streamer', return_value=SimpleNamespace(
                state=SimpleNamespace(playing=False, signalling=False))):
            app = AppTest.from_file(str(CODE / 'v3_demo.py')).run(timeout=120)
            self.assertFalse(app.exception)
            mode = next(x for x in app.radio if x.label == '影像來源')
            self.assertEqual(mode.value, '照片／影片')
            self.assertTrue(app.get('file_uploader'))
            mode.set_value('筆電鏡頭（即時）').run(timeout=120)
            self.assertFalse(app.exception)
            self.assertFalse(app.get('file_uploader'))
            self.assertTrue(any(x.label == '啟用即時辨識' for x in app.checkbox))
            session = app.session_state['_browser_camera_session']
            self.assertEqual(session.snapshot()['frames_received'], 0)

            # A playing stream locks source/model changes until the user stops it.
            app.session_state['_browser_camera_context'] = SimpleNamespace(
                state=SimpleNamespace(playing=True, signalling=False))
            app.run(timeout=120)
            self.assertTrue(next(x for x in app.radio if x.label == '影像來源').disabled)
            self.assertTrue(next(x for x in app.selectbox if x.label == '告警模型').disabled)

            app.session_state['_browser_camera_context'] = SimpleNamespace(
                state=SimpleNamespace(playing=False, signalling=False))
            app.run(timeout=120)
            next(x for x in app.radio if x.label == '影像來源').set_value('照片／影片').run(timeout=120)
            self.assertFalse(app.exception)
            self.assertIn(session.snapshot()['state'], ['stopping', 'stopped'])
            self.assertTrue(app.get('file_uploader'))


if __name__ == '__main__':
    unittest.main(verbosity=2)
