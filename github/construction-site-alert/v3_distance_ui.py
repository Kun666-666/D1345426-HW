"""Streamlit settings for the excavator warning range. Call once per media source."""
import hashlib
import json

import cv2
import numpy as np
import streamlit as st

from v3_distance import GroundPlane


def calibration_preview(frame, corners):
    h, w = frame.shape[:2]
    target_w = min(w, 950)
    target_h = max(2, round(target_w * h / w))
    view = cv2.resize(frame, (target_w, target_h))
    scale = np.array([target_w - 1, target_h - 1])
    grid = view.copy()
    for fraction in np.arange(.1, 1., .1):
        x, y = np.rint(fraction * scale).astype(int)
        cv2.line(grid, (x, 0), (x, target_h - 1), (245, 245, 245), 1)
        cv2.line(grid, (0, y), (target_w - 1, y), (245, 245, 245), 1)
    view = cv2.addWeighted(grid, .4, view, .6, 0)
    for fraction in np.arange(.1, 1., .1):
        x, y = np.rint(fraction * scale).astype(int)
        for point in [(x, 14), (1, y)]:
            cv2.putText(view, f"{fraction:.1f}", point, 0, .39, (0, 0, 0), 3)
            cv2.putText(view, f"{fraction:.1f}", point, 0, .39, (245, 245, 245), 1)
    points = np.asarray(corners)
    if points.shape == (4, 2) and np.isfinite(points).all() and np.all((points >= 0) & (points <= 1)):
        xy = np.rint(points * scale).astype(np.int32)
        cv2.polylines(view, [xy], True, (255, 210, 0), 2, cv2.LINE_AA)
        for char, pt in zip("ABCD", xy):
            pos = tuple(pt.tolist())
            cv2.circle(view, pos, 5, (255, 210, 0), -1)
            cv2.putText(view, char, pos, 0, .7, (10, 10, 10), 4)
            cv2.putText(view, char, pos, 0, .7, (255, 255, 255), 2)
    return view


def distance_controls(scene_key, frame_bgr=None):
    """Return an analyze_distance config. Use a stable unique key per image or clip."""
    key = "range_" + hashlib.sha256(str(scene_key).encode()).hexdigest()[:20]
    with st.expander("挖土機警戒半徑與距離設定"):
        labels = ["影像距離（像素）", "實測地面校正（公尺）", "關閉距離告警"]
        mode = st.radio("距離模式", labels, key=key+"_mode")
        if mode == labels[2]:
            return {"mode": "off"}
        st.caption("人員腳底點與挖土機接地中心皆取偵測框下緣中點。橘圈標示使用者指定的警戒半徑，機具實際迴轉軸與伸臂長度仍需現場確認。")
        if mode == labels[0]:
            percent = st.slider("警戒半徑占影像對角線（%）", 1, 100, 12, key=key+"_ratio")
            st.caption("可用一般照片或影片測試。畫面標示兩個接地點的像素距離，近大遠小會影響判斷。")
            return {"mode": "image", "radius_ratio": percent / 100.}

        st.write("請在固定鏡位的平坦地面選一個已量測的矩形，沿邊依序指定 A、B、C、D 四角。")
        if frame_bgr is None:
            st.info("上傳照片或取得影片首幀後可進行地面校正。")
            return {"mode": "off"}
        raw = st.text_area("四角影像座標，格式為四組 [x,y]，單位為畫面寬高比例",
                           value="", placeholder="[[0.25,0.35],[0.70,0.35],[0.90,0.85],[0.10,0.85]]",
                           key=key+"_corners")
        try:
            corners = np.asarray(json.loads(raw), dtype=float) if raw.strip() else np.empty((0, 2))
        except (ValueError, TypeError, OverflowError):
            corners = np.empty((0, 2))
        st.image(calibration_preview(frame_bgr, corners), channels="BGR",
                 caption="每格為畫面寬或高的 10%。請核對預覽中的四角順序與實測位置。")
        width = st.number_input("地面邊 AB 實測長度（公尺）", min_value=.01, max_value=10000.,
                                value=4., key=key+"_width")
        length = st.number_input("地面邊 BC 實測長度（公尺）", min_value=.01, max_value=10000.,
                                 value=3., key=key+"_length")
        radius = st.number_input("從機具接地中心起算的警戒半徑（公尺）", min_value=.01,
                                 max_value=10000., value=3., key=key+"_radius")
        st.caption("公尺數採地面平面投影，只判定兩個接地點均落在校正區內的組合。鏡頭移動、裁切、變焦或地面高低改變時，請重新取點。")
        h, w = frame_bgr.shape[:2]
        cfg = {"mode": "ground", "width_m": width, "length_m": length, "radius_m": radius,
               "corners": corners.tolist(), "reference_size": [w, h]}
        try:
            GroundPlane(cfg, w, h)
        except (ValueError, TypeError, cv2.error) as err:
            st.info(str(err) if raw.strip() else "請在預覽上確認四角位置後輸入座標。")
            return {"mode": "off"}
        signature = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
        if not st.checkbox("我已核對鏡位、地面四角及兩邊實測長度", key=key+"_confirm_"+signature):
            st.info("確認校正後啟用公尺距離告警。")
            return {"mode": "off"}
        return cfg
