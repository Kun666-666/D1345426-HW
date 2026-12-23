import json
import unittest
from pathlib import Path
import numpy as np
from augment_experiment import ROOT, OUT, transform_boxes, transform_image

class AugmentationChecks(unittest.TestCase):
    def test_horizontal_flip_roundtrip(self):
        boxes=[[.1,.2,.4,.8],[0.,0.,1.,1.]]
        flipped=transform_boxes(boxes,'horizontal_flip')
        np.testing.assert_allclose(flipped,[[.6,.2,.9,.8],[0.,0.,1.,1.]])
        np.testing.assert_allclose(transform_boxes(flipped,'horizontal_flip'),boxes)
    def test_pixel_flip_and_photometric_bounds(self):
        frame=np.arange(5*8*3,dtype=np.uint8).reshape(5,8,3)
        np.testing.assert_array_equal(transform_image(frame,'horizontal_flip'),frame[:,::-1])
        for name in ['dark_080','bright_120','contrast_080','blur_3x3']:
            result=transform_image(frame,name)
            self.assertEqual(result.shape,frame.shape)
            self.assertEqual(result.dtype,np.uint8)
            self.assertEqual(transform_boxes([[.1,.2,.4,.8]],name),[[.1,.2,.4,.8]])
    def test_all_outputs_retain_train_source_and_labels(self):
        if not (OUT/'manifest.jsonl').is_file():
            self.skipTest('Requires locally prepared augmentation images and labels; see docs/DEVELOPMENT.md')
        records=[json.loads(s) for s in (OUT/'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual(len(records),444)
        self.assertEqual(len({r['source'] for r in records}),74)
        self.assertEqual(sum(r['truth'] for r in records),222)
        for row in records:
            self.assertEqual(row['split'],'train')
            lines=(ROOT/row['label']).read_text().splitlines()
            self.assertEqual(sum(line.startswith('1 ') for line in lines),len(row['risk_boxes']))
            actual=[]
            for line in lines:
                cls,x,y,w,h=map(float,line.split())
                if int(cls)==1:actual.append([x-w/2,y-h/2,x+w/2,y+h/2])
            np.testing.assert_allclose(np.asarray(actual).reshape(-1,4),np.asarray(row['risk_boxes']).reshape(-1,4),atol=1e-8)

if __name__=='__main__': unittest.main(verbosity=2)
