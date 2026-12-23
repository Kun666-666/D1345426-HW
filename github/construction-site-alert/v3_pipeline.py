"""Run detection once per frame and pass distinct event types to the duty desk."""
from pathlib import Path
from uuid import uuid4
import cv2
import joblib
from engine import analyze
from v3_distance import analyze_distance
from v3_notify import publish

ROOT = Path(__file__).resolve().parent
MODELS = {'V1 基準版': None, 'V2 降誤報版': 'relation_v2.joblib',
          'V3 擴增試驗版': 'v3_relation_pixels.joblib'}
V4_OPTION = 'V4 真實照片補訓版'
if (ROOT/'weights/v4_policy.joblib').is_file():
    MODELS[V4_OPTION] = 'v4_policy.joblib'
if (ROOT/'weights/v4_augmentation.joblib').is_file():
    MODELS['V4A 資料擴增實驗版'] = 'v4_augmentation.joblib'

def read_policy(version):
    name = MODELS[version]
    return joblib.load(ROOT/'weights'/name) if name else 'baseline'

def inspect_frame(frame, detector, people_detector, policy, distance, polygon=None, automatic=True):
    conf, margin = .58, .15
    is_v4 = isinstance(policy, dict) and policy.get('kind') == 'v4'
    if isinstance(policy, dict) and not is_v4:
        conf, margin = policy['config']['risk_conf'], policy['config']['margin']
    boxes = {}
    if is_v4 and automatic:
        from v4_model import analyze_v4
        display, detections = analyze_v4(frame, detector, people_detector, policy, polygon=polygon,
                                         automatic=True, observations=boxes)
    else:
        display, detections = analyze(frame, detector, people_detector, polygon, margin, conf,
                                      automatic, policy='baseline' if is_v4 else policy, observations=boxes)
    display, radius_events, measurements = analyze_distance(display, boxes['people'], boxes['machines'],
                                                           distance if automatic else {'mode':'off'})
    events = [*detections, *radius_events]
    if radius_events and not detections:
        cv2.rectangle(display,(0,0),(display.shape[1],36),(20,90,175),-1)
        label='GROUND RADIUS - REVIEW' if distance['mode']=='ground' else 'IMAGE RADIUS - REVIEW'
        cv2.putText(display,label,(10,25),0,.62,(255,255,255),2)
    return display, events, measurements

def alerts(events, send_distance):
    descriptions = {}
    for item in events:
        for kind in item['type'].split('+'):
            if kind == 'machine_distance':
                if send_distance:
                    category = 'ground_radius' if item['unit']=='m' else 'image_radius'
                    distance = item['distance']
                    old = descriptions.get(category)
                    if old is None or old[0] > distance:
                        descriptions[category] = (distance, f"人員距機具約 {distance:.2f} {item['unit']}，警戒半徑 {item['radius']:.2f} {item['unit']}。")
            elif kind == 'configured_zone':
                descriptions[kind] = (0,'人員腳底點進入自訂禁入區。')
            else:
                descriptions['model_alert'] = (0, '挖土機與人員的判斷觸發告警，請檢查來源畫面。')
    return {name:value[1] for name,value in descriptions.items()}

class EpisodeSender:
    def __init__(self, source, publish_event=publish):
        self.source = source
        self.run_id = uuid4().hex
        self.publish_event = publish_event
        self.active = set()
        self.history = []

    def update(self, messages, seconds=None):
        current = set(messages)
        for name in sorted(self.active.symmetric_difference(current)):
            started = name in current
            response = self.publish_event(self.source, name, messages.get(name,''), run_id=self.run_id,
                                          frame_seconds=seconds, active=started)
            self.history.append({'category':name,'active':started,'seconds':seconds,**response})
            if started:
                self.active.add(name)
            else:
                self.active.discard(name)
