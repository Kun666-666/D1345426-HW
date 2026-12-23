"""Construction safety upload client and local inference server."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time

import cv2
import imageio_ffmpeg
import numpy as np
import streamlit as st
from ultralytics import YOLO

from v3_distance_ui import distance_controls
from browser_camera_ui import render_camera, camera_is_active, close_idle_camera
from v3_notify import DASHBOARD_URL, ensure_server
from v3_pipeline import EpisodeSender, MODELS, ROOT, V4_OPTION, alerts, inspect_frame, read_policy

EXAMPLES = ROOT/'assets/examples'
VIDEO_SUFFIXES = {'.mp4','.mov','.avi'}
st.set_page_config(page_title='工地告警｜影像上傳站',layout='wide')
st.title('工地危險區域告警')
st.markdown("""
<style>
.block-container {max-width:1280px;padding-top:2rem;}
[data-testid="stSidebar"] {border-right:1px solid #dce5e5;}
div[data-testid="stMetric"] {background:#eef5f4;padding:1rem;border-radius:12px;}
button[kind="primary"] {min-height:3rem;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def models():
    return YOLO(str(ROOT/'weights/best.pt')), YOLO(str(ROOT/'weights/yolo11n.pt')), threading.Lock()

@st.cache_resource
def policy_for(version, modified):
    return read_policy(version)

@contextmanager
def video_reader(content, suffix):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)/('source'+suffix)
        path.write_bytes(content)
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened(): raise ValueError('無法讀取影片，請改用 MP4。')
            yield cap,Path(directory)
        finally:
            cap.release()

def evaluate_video(content, suffix, evaluate, events_for, progress):
    frames = 0
    observations = []
    with video_reader(content,suffix) as (cap,directory):
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps<=0: raise ValueError('缺少有效的影片幀率。')
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width,height = int(cap.get(3)),int(cap.get(4))
        temp = directory/'marked.mp4'
        writer = cv2.VideoWriter(str(temp),cv2.VideoWriter_fourcc(*'mp4v'),fps,(width,height))
        if not writer.isOpened(): raise ValueError('輸出影片編碼器無法使用。')
        try:
            while True:
                ok,frame = cap.read()
                if not ok: break
                out, events, distances = evaluate(frame)
                seconds = frames/fps
                events_for(events, seconds)
                if events or distances:
                    observations.append({'frame':frames,'seconds':round(seconds,3),'events':events,'pairs':distances})
                writer.write(out)
                frames+=1
                if frames%10==0: progress.progress(min(frames/max(total,frames),1.),text=f'已分析 {frames} 個影格')
        finally:
            writer.release()
        if not frames: raise ValueError('影片沒有可讀取的影格。')
        final=directory/'result.mp4'
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-i',str(temp),
                        '-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(final)],check=True)
        progress.empty()
        return final.read_bytes(),frames,observations

try:
    ensure_server()
    if os.environ.get('V3_LAN_UPLOAD')=='1':
        st.caption(f'此為區網上傳站。值班人員可在伺服器電腦開啟 {DASHBOARD_URL} 接收通知。')
    else:
        st.link_button('開啟值班台',DASHBOARD_URL)
except (OSError,RuntimeError,ValueError) as exc:
    st.warning(f'值班台暫時無法連線。{exc}')
st.caption('上傳照片或錄好的影片後，伺服器會執行辨識。值班台可在另一個瀏覽器視窗接收警報、開啟提示音並確認事件。')
st.caption('可上傳照片／影片，或切換到筆電鏡頭模式，在網頁內即時預覽與辨識。')
camera_active = camera_is_active()
input_mode = st.radio('影像來源', ['照片／影片', '筆電鏡頭（即時）'], horizontal=True, key='media_input_mode', disabled=camera_active)

versions=list(MODELS)
initial=versions.index(V4_OPTION) if V4_OPTION in versions and os.getenv('CONSTRUCTION_DEMO_TRACK')=='V4' else 0
version = st.sidebar.selectbox('告警模型',versions,index=initial,disabled=camera_active)
scene = st.sidebar.selectbox('作業場景',['挖土機作業','吊掛路徑禁入區','施工升降機下方','高處落物禁入區'],disabled=camera_active)
automatic = scene == '挖土機作業'
polygon=None
if not automatic or st.sidebar.checkbox('加設人工禁入區',disabled=camera_active):
    st.sidebar.caption('依鏡位設定區域，系統會檢查人員腳底點。座標為畫面寬高的比例。')
    raw_zone=st.sidebar.text_area('禁入區頂點','[[0.25,0.45],[0.75,0.45],[0.85,0.95],[0.15,0.95]]',disabled=camera_active)
    try:
        xy=np.asarray(json.loads(raw_zone),np.float32)
        if xy.ndim!=2 or xy.shape[1]!=2 or len(xy)<3 or not np.isfinite(xy).all() or xy.min()<0 or xy.max()>1 or cv2.contourArea(xy)<1e-6:
            raise ValueError()
        polygon=xy.tolist()
    except (TypeError,ValueError):
        st.error('請沿邊輸入至少三個不同頂點，構成有面積的區域。');st.stop()
notify = st.sidebar.checkbox('傳送告警到值班台',True)
if version.startswith('V3'): st.caption('擴增試驗版使用人員與機具的相對位置來判斷風險。成績與採用決定請見 V3 實測報告。')
if version==V4_OPTION: st.caption('此版本以新增的真實工地照片訓練。勾選傳送後，可在值班台確認本次辨識觸發的事件。')
if version.startswith('V4A'): st.caption('資料擴增實驗模型。比較結果見 results/augmentation_experiment。此選項沿用 V4 推論流程與通知功能。')
if input_mode == '筆電鏡頭（即時）':
    render_camera(models, policy_for, version, polygon, automatic, notify)
    st.stop()
close_idle_camera()
upload=st.file_uploader('上傳工地照片或影片',type=['jpg','jpeg','png','mp4','mov','avi'])
sample_folders=[EXAMPLES]
if version==V4_OPTION:sample_folders.append(ROOT/'assets/demo')
samples={p.name:p for folder in sample_folders for p in sorted(folder.glob('*'))
         if p.suffix.lower() in VIDEO_SUFFIXES|{'.jpg','.png'}}
sample=st.selectbox('或使用示範素材',['請選擇',*samples]) if samples and not upload else '請選擇'
if not upload and sample=='請選擇': st.info('請選擇一張照片或一段影片開始。'); st.stop()
name=Path(upload.name if upload else sample).name
content=upload.getvalue() if upload else samples[name].read_bytes()
suffix=Path(name).suffix.lower()
is_video=suffix in VIDEO_SUFFIXES
digest=hashlib.sha256(content).hexdigest()
external_credit=ROOT/'outputs/v4/samples/來源.json'
if version==V4_OPTION and external_credit.is_file() and digest==json.loads(external_credit.read_text(encoding='utf8'))['sha256']:
    st.caption('外部保留案例 #77，攝影 NIOSH/John Rekus/elcosh.org。 [原始圖說](https://elcosh.org/image/351/i000077/77.html) · [eLCOSH](https://elcosh.org/) · [CPWR](https://www.cpwr.com/)')
classroom_sources = ROOT / 'outputs/v4/samples/示範素材來源與逐幀紀錄.json'
if classroom_sources.is_file():
    credits = json.loads(classroom_sources.read_text(encoding='utf-8-sig'))
    photographs = credits['photo_records']
    if digest in {p['sha256'] for p in photographs} or digest == credits['video']['sha256']:
        st.caption('課堂操作使用訓練開發照片。攝影資料由 Yi Cui 等人提供，回放影片由兩張實照交替組成。'
                   ' [SafeBuild-Bench 資料集](https://huggingface.co/datasets/peter23333/SafeBuild-Bench)'
                   ' · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)')
try:
    if is_video:
        with video_reader(content,suffix) as (cap,_):
            ok,preview=cap.read()
            if not ok: raise ValueError('影片缺少可讀取的影格。')
    else:
        preview=cv2.imdecode(np.frombuffer(content,np.uint8),cv2.IMREAD_COLOR)
        if preview is None:raise ValueError('照片讀取失敗。')
except (ValueError,cv2.error) as exc:
    st.error(str(exc));st.stop()
distance=distance_controls(digest,preview) if automatic else {'mode':'off'}
send_radius=st.checkbox('將半徑內的人員另送距離警報',value=distance['mode']=='ground',key='send_'+distance['mode']) if distance['mode']!='off' and notify else False
if automatic and distance['mode']=='image':st.caption('像素距離反映畫面上的接近程度。勾選後值班台會把距離事件和模型事件分開列出。')
signature=json.dumps([digest,version,scene,polygon,distance,notify,send_radius,name],sort_keys=True)
if st.button('開始辨識',type='primary'):
    started_at = time.perf_counter()
    st.session_state.pop('v3_result',None)
    sender=EpisodeSender(name[:180])
    delivery_errors=[]
    def send(events,seconds=None):
        if notify:
            try:sender.update(alerts(events,send_radius),seconds)
            except (ValueError,OSError,RuntimeError) as exc:
                if str(exc) not in delivery_errors:delivery_errors.append(str(exc))
    try:
        detector, persons, lock=models()
        file=MODELS[version]
        policy=policy_for(version,(ROOT/'weights'/file).stat().st_mtime_ns if file else 0)
        def evaluate(frame):
            with lock:return inspect_frame(frame,detector,persons,policy,distance,polygon,automatic)
        if is_video:
            rendered,count,rows=evaluate_video(content,suffix,evaluate,send,st.progress(0))
        else:
            annotated,events,pairs=evaluate(preview)
            send(events)
            rendered=cv2.imencode('.jpg',annotated)[1].tobytes()
            count=1;rows=[{'frame':0,'events':events,'pairs':pairs}]
        record={'run_id':sender.run_id,'source':name,'sha256':digest,'version':version,'scene':scene,
                'range_settings':distance,'polygon':polygon,'notify_enabled':notify,'radius_notifications':send_radius,
                'frames':count,'observations':rows,'transmissions':sender.history,'delivery_errors':delivery_errors}
        record['elapsed_seconds'] = round(time.perf_counter() - started_at, 2)
        record['threshold'] = policy.get('threshold') if isinstance(policy, dict) else None
        log_dir=ROOT/('outputs/v4/runs' if version==V4_OPTION else 'outputs/v3/runs')
        log_dir.mkdir(parents=True,exist_ok=True)
        (log_dir/(sender.run_id+'.json')).write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
        st.session_state.v3_result=(signature,rendered,record)
    except Exception as exc:
        st.error(f'分析中斷：{exc}')
result=st.session_state.get('v3_result')
if result and result[0]==signature:
    _,rendered,record=result
    incidents={x['id'] for x in record['transmissions'] if x.get('id') and x.get('active')}
    st.subheader('辨識結果')
    summary = st.columns(3)
    summary[0].metric('已分析影格', record['frames'])
    summary[1].metric('已送達值班事件', len(incidents))
    summary[2].metric('分析耗時', f"{record.get('elapsed_seconds', 0):.2f} 秒")
    detected = any(row['events'] for row in record['observations'])
    if detected:
        st.warning('影像中有告警線索，請核對人員位置與現場狀態。')
    else:
        st.info('本次未觸發告警。可查看原圖與標記結果，人工確認遮擋或遠處人員。')
    if not record['notify_enabled']:
        st.caption('本次通知開關已關閉。辨識紀錄已保存在本機。')
    if record['delivery_errors']:st.error('部分通知傳送失敗。'+' / '.join(record['delivery_errors']))
    if record['transmissions']:
        st.write('告警傳送時間線')
        st.dataframe([
            {'影片秒數': event.get('seconds'), '事件': '開始告警' if event['active'] else '解除',
             '種類': event['category'], '工作站編號': event.get('id'),
             '送達狀態': event.get('status')}
            for event in record['transmissions']
        ], hide_index=True, use_container_width=True)
    if is_video:st.video(rendered)
    else:
        original, marked = st.columns(2)
        original.image(preview, channels='BGR', caption='輸入影像', width='stretch')
        marked.image(rendered, caption='模型標記結果', width='stretch')
    st.download_button('下載警示影像',rendered,'result.mp4' if is_video else 'result.jpg',mime='video/mp4' if is_video else 'image/jpeg')
    st.download_button('下載辨識與傳送紀錄',json.dumps(record,ensure_ascii=False,indent=2).encode(),'events.json','application/json')
    if not is_video:
        with st.expander('檢視事件及人機距離'):st.json(record['observations'])
else:st.image(preview,channels='BGR',caption='輸入畫面',width='stretch')
