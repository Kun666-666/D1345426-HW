import unittest,tempfile
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError
import v3_notify as notify

class Reliability(unittest.TestCase):
 def test_photo_retry_and_restart(self):
  with tempfile.TemporaryDirectory() as d:
   db=Path(d)/'alarm.sqlite3'; store=notify.IncidentStore(db)
   data=dict(source_id='photo.jpg',category='model_alert',run_id='photo-run',message='Check worker',observed_at=123456.)
   first=store.receive(data); store=notify.IncidentStore(db)
   again=store.receive(data)
   self.assertEqual(first['id'],again['id']);self.assertFalse(again['created'])
   self.assertEqual(store.list()['items'][0]['samples'],1)
 def test_sender_lost_response(self):
  with tempfile.TemporaryDirectory() as d:
   store=notify.IncidentStore(Path(d)/'alarm.sqlite3'); seen=[]
   def post(endpoint,payload):
    result=store.receive(payload);seen.append(payload.copy())
    if len(seen)==1:raise URLError('reply lost')
    return result
   with patch.object(notify,'ensure_server'),patch.object(notify,'_http',side_effect=post),patch.object(notify.time,'sleep'):
    notify.publish('photo','model_alert','check',run_id='test')
   self.assertEqual(seen[0],seen[1]);self.assertEqual(store.list()['items'][0]['samples'],1)
 def test_retry_exhaustion(self):
  with patch.object(notify,'ensure_server'),patch.object(notify,'_http',side_effect=URLError('offline')) as post,patch.object(notify.time,'sleep'):
   with self.assertRaises(URLError):notify.publish('p','model_alert','check',run_id='x')
   self.assertEqual(post.call_count,3)

if __name__=='__main__':unittest.main(verbosity=2)
