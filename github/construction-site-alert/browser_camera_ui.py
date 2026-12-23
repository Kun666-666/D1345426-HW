"""Browser-owned camera mode for the existing Streamlit construction demo."""
from pathlib import Path
import json

import streamlit as st
from streamlit_webrtc import webrtc_streamer

from browser_camera_runtime import CameraSession
from v3_pipeline import MODELS, ROOT, inspect_frame


def camera_is_active():
    context = st.session_state.get('_browser_camera_context')
    return bool(context and (context.state.playing or context.state.signalling))


def close_idle_camera():
    session = st.session_state.get('_browser_camera_session')
    if session is not None:
        session.finish()


def render_camera(models, policy_for, version, polygon, automatic, notify):
    st.subheader('筆電鏡頭即時辨識')
    st.write('按「開啟鏡頭」，允許瀏覽器使用相機，即可在此查看即時影像；按「停止鏡頭」結束。')
    st.caption('使用開啟此網頁的裝置鏡頭，不需外接 USB。只取用影像，不使用麥克風。')
    enabled = st.checkbox('啟用即時辨識', value=True, key='browser_camera_inference')
    interval = st.select_slider('辨識間隔（秒）', options=[0.3, 0.5, 1.0, 2.0], value=0.5,
                                key='browser_camera_interval')
    st.caption('取消勾選可只預覽；辨識更新速度取決於電腦效能。停止鏡頭後可切換來源、模型與場景。')

    evaluate = lambda frame: (frame, [], [])
    if enabled:
        with st.spinner('正在準備辨識模型……'):
            detector, people, model_lock = models()
            file = MODELS[version]
            policy = policy_for(version, (ROOT / 'weights' / file).stat().st_mtime_ns if file else 0)

        def evaluate(frame):
            with model_lock:
                return inspect_frame(frame, detector, people, policy, {'mode': 'off'}, polygon, automatic)

    session = st.session_state.get('_browser_camera_session')
    if session is None or session.snapshot().get('state') in ('stopping', 'stopped') or session.snapshot().get('completed_at'):
        if session is not None:
            st.session_state['_browser_camera_previous'] = session
        session = CameraSession(evaluate=evaluate, enabled=enabled, notify=notify, interval=float(interval),
                                source='瀏覽器筆電鏡頭', output_dir=ROOT / 'outputs/browser_camera')
        st.session_state['_browser_camera_session'] = session
    session.configure(evaluate=evaluate, enabled=enabled, notify=notify, interval=float(interval),
                      configuration={'version': version, 'polygon': polygon, 'automatic': automatic})

    context = webrtc_streamer(
        key='construction-browser-camera',
        video_frame_callback=session.video_frame_callback,
        on_video_ended=session.finish,
        async_processing=True,
        rtc_configuration={'iceServers': []},
        media_stream_constraints={
            'video': {'width': {'ideal': 640}, 'height': {'ideal': 480}, 'frameRate': {'ideal': 10, 'max': 15}},
            'audio': False,
        },
        media_toggle_controls=False,
        video_html_attrs={'autoPlay': True, 'controls': False, 'muted': True,
                          'style': {'width': '100%', 'maxHeight': '560px', 'objectFit': 'contain'}},
        translations={
            'start': '開啟鏡頭', 'stop': '停止鏡頭', 'select_device': '選擇鏡頭',
            'select_camera': '選擇相機', 'device_ask_permission': '請允許瀏覽器使用相機。',
            'device_not_available': '找不到可用的相機，請檢查是否被其他程式占用。',
            'device_access_denied': '相機存取未獲允許，請在瀏覽器允許此頁面使用相機。',
            'media_api_not_available': '目前瀏覽器無法取用相機，請在本機網址使用支援相機的瀏覽器。',
        },
    )
    st.session_state['_browser_camera_context'] = context
    active = bool(context.state.playing or context.state.signalling)
    if active != st.session_state.get('_browser_camera_live', False):
        st.session_state['_browser_camera_live'] = active
        st.rerun()

    @st.fragment(run_every=1.0)
    def camera_status():
        data = session.snapshot()
        metrics = st.columns(3)
        metrics[0].metric('已辨識影格', data.get('frames_analyzed', 0))
        metrics[1].metric('告警事件', sum(bool(x.get('active')) for x in data.get('transmissions', [])))
        metrics[2].metric('最近辨識耗時', f"{(data.get('last_inference_ms') or 0):.0f} ms")
        if data.get('errors'):
            for message in data['errors'][-3:]:
                st.error(message.get('message', str(message)) if isinstance(message, dict) else str(message))
        if data.get('frames_received', 0):
            if data.get('state') in ('stopping', 'stopped'):
                st.info('鏡頭已停止。')
            elif not enabled:
                st.info('相機預覽中，即時辨識已暫停。')
            elif data.get('last_risk'):
                st.warning('畫面觸發風險告警，請查看標記與值班台。')
            elif data.get('frames_analyzed', 0):
                st.success('目前未觸發模型風險告警。')
            else:
                st.info('已收到鏡頭影像，正在辨識第一個影格……')
        else:
            st.info('等待開啟鏡頭。若瀏覽器要求相機權限，請選擇允許。')
        if data.get('transmissions'):
            st.dataframe([
                {'鏡頭秒數': e.get('seconds'), '事件': '開始告警' if e['active'] else '解除',
                 '種類': e['category'], '值班台編號': e.get('id'), '送達狀態': e.get('status')}
                for e in data['transmissions']
            ], hide_index=True, use_container_width=True)
        if data.get('frames_received', 0):
            st.download_button('下載本次鏡頭辨識紀錄', json.dumps(data, ensure_ascii=False, indent=2).encode('utf-8'),
                               'camera_events.json', 'application/json', key='browser_camera_record')

    camera_status()
    previous = st.session_state.get('_browser_camera_previous')
    if previous is not None:
        data = previous.snapshot()
        if data.get('frames_received', 0):
            st.download_button('下載上次已停止的鏡頭紀錄', json.dumps(data, ensure_ascii=False, indent=2).encode('utf-8'),
                               'previous_camera_events.json', 'application/json', key='browser_camera_previous_record')
    st.caption('鏡頭模式保存辨識與告警的 JSON 紀錄；不會自動儲存相機照片或影片。')
