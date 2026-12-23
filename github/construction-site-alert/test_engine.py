import unittest
from engine import inside,AlarmState,analyze
import numpy as np
class GeometryTests(unittest.TestCase):
    def test_boundary_and_outside(self):
        p=[(0,0),(1,0),(1,1),(0,1)]
        self.assertTrue(inside((0,.5),p));self.assertTrue(inside((.5,.5),p));self.assertFalse(inside((1.1,.5),p))
    def test_immediate_alert_and_release(self):
        a=AlarmState(1)
        self.assertEqual(a.update(True,0),(True,True));self.assertEqual(a.update(True,.1),(True,False))
        self.assertEqual(a.update(False,.5),(True,False));self.assertEqual(a.update(False,1.6),(False,False))
    def test_reentry_resets_clear_timer(self):
        a=AlarmState(1);a.update(True,0);a.update(False,.5);a.update(True,.9)
        self.assertTrue(a.update(False,1.6)[0]);self.assertFalse(a.update(False,2.7)[0])
    def test_normalized_polygon_inference(self):
        class Arr:
            def cpu(self):return self
            def numpy(self):return np.array([40,20,60,80])
        class Box:xyxy=[Arr()];conf=[.9]
        class Result:boxes=[Box()]
        class People:
            def predict(self,*args,**kwargs):return [Result()]
        frame=np.zeros((100,100,3),dtype=np.uint8)
        out,events=analyze(frame,None,People(),polygon=[(.3,.5),(.7,.5),(.7,.9),(.3,.9)],automatic_machine=False)
        self.assertEqual(out.shape,frame.shape);self.assertEqual(events[0]['type'],'configured_zone')
        _,events=analyze(frame,None,People(),polygon=[(.0,.0),(.2,.0),(.2,.2)],automatic_machine=False)
        self.assertEqual(events,[])
if __name__=='__main__':unittest.main()
