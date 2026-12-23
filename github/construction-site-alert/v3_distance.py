"""Estimate person-to-machine distance using the bottom midpoint of each detection.

Public input boxes use source-image pixel coordinates [x1,y1,x2,y2,(score)].
The caller filters object classes and confidences. Calibrated measurements are
restricted to the measured ground rectangle to avoid extrapolating off-plane.
"""
import math

import cv2
import numpy as np


def _positive(value, label, maximum=None):
    number = float(value)
    if not math.isfinite(number) or number <= 0 or (maximum is not None and number > maximum):
        raise ValueError(f"{label}超出可用範圍")
    return number


class GroundPlane:
    """Project a normalized image rectangle's four measured corners to metres."""

    def __init__(self, config, width, height):
        self.scale = np.array([width - 1, height - 1], dtype=np.float64)
        reference = np.asarray(config.get("reference_size", []), dtype=float)
        if reference.shape != (2,) or not np.isfinite(reference).all() or np.any(reference <= 1):
            raise ValueError("請提供校正影像的寬與高")
        if abs((width / height) / (reference[0] / reference[1]) - 1) > .005:
            raise ValueError("影像寬高比已改變，請重新校正此鏡位")
        self.width_m = _positive(config["width_m"], "地面實測寬度", 10000)
        self.length_m = _positive(config["length_m"], "地面實測長度", 10000)
        self.image_corners = np.asarray(config["corners"], dtype=np.float32)
        if (self.image_corners.shape != (4, 2) or not np.isfinite(self.image_corners).all()
                or np.any(self.image_corners < 0) or np.any(self.image_corners > 1)):
            raise ValueError("校正需依地面矩形的順序填入四個正規化影像座標，每個座標都是 0 至 1")
        if not cv2.isContourConvex(self.image_corners) or cv2.contourArea(self.image_corners) < .001:
            raise ValueError("校正四角需構成足夠大的凸四邊形，請檢查順序、重複點與共線點")
        self.world_corners = np.asarray([[0, 0], [self.width_m, 0],
                                         [self.width_m, self.length_m], [0, self.length_m]], np.float32)
        self.forward = cv2.getPerspectiveTransform(self.image_corners, self.world_corners)
        if not np.isfinite(self.forward).all() or np.linalg.cond(self.forward) > 1e8:
            raise ValueError("校正點太靠近或幾何條件不穩定，請重新取點")
        self.inverse = np.linalg.inv(self.forward)

    def ground_position(self, pixel):
        pt = np.asarray(pixel, dtype=float) / self.scale
        if cv2.pointPolygonTest(self.image_corners, tuple(map(float, pt)), True) < -1e-6:
            return None
        mapped = self.forward @ np.asarray([*pt, 1.])
        if abs(mapped[2]) < 1e-10:
            return None
        return mapped[:2] / mapped[2]

    def projected_zone(self, center, radius):
        angles = np.linspace(0., 2 * np.pi, 128, endpoint=False)
        circle = (center + radius * np.c_[np.cos(angles), np.sin(angles)]).astype(np.float32)
        area, clipped = cv2.intersectConvexConvex(circle, self.world_corners)
        if area <= 0 or clipped is None:
            return None
        xy = cv2.perspectiveTransform(clipped, self.inverse).reshape(-1, 2)
        return np.rint(np.clip(xy, 0., 1.) * self.scale).astype(np.int32)


def _detections(boxes, width, height):
    visible = []
    for index, box in enumerate(boxes):
        coords = np.asarray(box, dtype=float).ravel()[:4]
        if len(coords) != 4 or not np.isfinite(coords).all():
            continue
        x1, y1, x2, y2 = np.clip(coords, [0, 0, 0, 0], [width-1, height-1, width-1, height-1])
        if x2 <= x1 or y2 <= y1:
            continue
        visible.append((index, [(x1 + x2) / 2, y2], np.rint([x1, y1, x2, y2]).astype(int).tolist()))
    return visible


def _xy(point):
    return tuple(np.rint(point).astype(int).tolist())


def _write_label(out, text, point, color):
    x, y = _xy(point)
    width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .5, 1)[0][0]
    x = max(0, min(x, out.shape[1] - width - 2))
    y = min(out.shape[0] - 2, max(14, y - 5))
    for stroke, shade in [(3, (20, 20, 20)), (1, color)]:
        cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .5, shade, stroke, cv2.LINE_AA)


def analyze_distance(frame_bgr, people_boxes, excavator_boxes, config=None):
    """Return annotated BGR image, radius-entry flags for this frame, and pair rows.

    image: radius_ratio as a fraction of the image diagonal (default 0.12).
    ground: corners, width_m, length_m, radius_m, reference_size=[width,height].
    off: return an unannotated copy. Events describe presence, not episode starts.
    """
    out = frame_bgr.copy()
    cfg = {"mode": "image"} if config is None else config
    mode = cfg["mode"]
    if mode == "off":
        return out, [], []
    if mode not in ("image", "ground"):
        raise ValueError("未知的距離計算模式")
    h, w = out.shape[:2]
    if min(h, w) < 2 or out.ndim != 3 or out.shape[2] != 3:
        raise ValueError("距離判斷需要有效的三通道影像")
    plane = GroundPlane(cfg, w, h) if mode == "ground" else None
    diagonal = math.hypot(w-1, h-1)
    radius = (_positive(cfg["radius_m"], "警報半徑", 10000) if plane else
              _positive(cfg.get("radius_ratio", .12), "影像半徑比例", 1) * diagonal)
    unit = "m" if plane else "px"
    orange = (0, 175, 255)
    red = (35, 20, 255)
    if plane:
        corners = np.rint(plane.image_corners * plane.scale).astype(np.int32)
        cv2.polylines(out, [corners], True, (230, 190, 40), 1, cv2.LINE_AA)
    machines = _detections(excavator_boxes, w, h)
    people = _detections(people_boxes, w, h)
    project = plane.ground_position if plane else np.asarray
    centers = {}
    for idx, anchor, box in machines:
        center = project(anchor)
        centers[idx] = center
        if center is None:
            _write_label(out, f"M{idx+1} outside calibration", anchor, orange)
            continue
        if plane:
            points = plane.projected_zone(center, radius)
            if points is not None:
                cv2.polylines(out, [points], True, orange, 2, cv2.LINE_AA)
        else:
            cv2.circle(out, _xy(anchor), max(1, round(radius)), orange, 2, cv2.LINE_AA)
        cv2.drawMarker(out, _xy(anchor), orange, cv2.MARKER_CROSS, 12, 2)
        _write_label(out, f"M{idx+1}", anchor, orange)
    events, rows = [], []
    for pidx, foot, box in people:
        position = project(foot)
        measured = []
        for midx, anchor, _ in machines:
            center = centers[midx]
            row = {"person_index": pidx, "machine_index": midx, "mode": mode, "unit": unit,
                   "box": box, "foot_px": list(map(float, foot)), "machine_anchor_px": list(map(float, anchor)),
                   "anchor_method": "box_bottom_midpoints", "radius": round(radius, 6)}
            if position is None or center is None:
                row.update(status="outside_calibrated_area", distance=None, within_radius=None)
            else:
                distance = float(np.linalg.norm(position - center))
                # Include the mathematical perimeter; tolerance is for coordinate roundoff.
                inside = distance <= radius + max(1e-7, radius * 1e-6)
                row.update(status="measured", distance=round(distance, 6), within_radius=bool(inside))
                if mode == "image":
                    row["distance_diagonal_ratio"] = round(distance / diagonal, 6)
                if inside:
                    events.append({"type": "machine_distance", **row})
                measured.append((distance, midx, anchor, inside))
            rows.append(row)
        if measured:
            dist, nearest, anchor, inside = min(measured, key=lambda item: item[0])
            color = red if inside else (90, 225, 100)
            cv2.line(out, _xy(anchor), _xy(foot), color, 2, cv2.LINE_AA)
            cv2.circle(out, _xy(foot), 4, color, -1)
            _write_label(out, f"P{pidx+1}-M{nearest+1} {dist:.2f}{unit}", foot, color)
        elif plane and machines:
            _write_label(out, f"P{pidx+1} unmeasured", foot, orange)
    return out, events, rows
