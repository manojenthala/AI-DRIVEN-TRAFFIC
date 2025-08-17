import os
import time
import tempfile
import uuid
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict

import cv2
import numpy as np
import requests
import streamlit as st
from ultralytics import YOLO


VEHICLE_CLASS_IDS = [1, 2, 3, 5, 7]  # bicycle, car, motorcycle, bus, truck


@dataclass
class AlertConfig:
	alert_on_warning: bool
	min_alert_interval_secs: int
	webhook_url: Optional[str]


@dataclass
class CongestionThresholds:
	occupancy_percent_threshold: float
	vehicle_count_threshold: int
	warning_ratio: float


@dataclass
class RoiRect:
	top: int
	left: int
	bottom: int
	right: int

	def to_tuple(self) -> Tuple[int, int, int, int]:
		return self.top, self.left, self.bottom, self.right


class CongestionState:
	NORMAL = "NORMAL"
	WARNING = "WARNING"
	CONGESTED = "CONGESTED"


class ExponentialMovingAverage:
	def __init__(self, alpha: float) -> None:
		self.alpha = float(alpha)
		self.value: Optional[float] = None

	def update(self, new_value: float) -> float:
		if self.value is None:
			self.value = new_value
		else:
			self.value = self.alpha * new_value + (1.0 - self.alpha) * self.value
		return self.value


class TrafficCongestionDetector:
	def __init__(
		self,
		model_name: str,
		confidence_threshold: float,
		roi_rect: RoiRect,
		frame_shape: Tuple[int, int, int],
		thresholds: CongestionThresholds,
		alert_config: AlertConfig,
		fps_smoothing_window_secs: float = 2.0,
		device: str = "cpu",
	) -> None:
		self.model = YOLO(model_name)
		self.confidence_threshold = float(confidence_threshold)
		self.thresholds = thresholds
		self.alert_config = alert_config
		self.device = device

		h, w, _ = frame_shape
		top, left, bottom, right = roi_rect.to_tuple()
		self.roi_mask = np.zeros((h, w), dtype=np.uint8)
		self.roi_mask[top:bottom, left:right] = 255
		self.roi_area_pixels = int(np.count_nonzero(self.roi_mask))

		self.ema_occupancy = ExponentialMovingAverage(alpha=self._alpha_from_seconds(fps_smoothing_window_secs))
		self.ema_count = ExponentialMovingAverage(alpha=self._alpha_from_seconds(fps_smoothing_window_secs))

		self.last_alert_ts: Optional[float] = None
		self.last_state: str = CongestionState.NORMAL
		self.class_names = self._load_model_class_names()

	def _alpha_from_seconds(self, window_secs: float) -> float:
		window_secs = max(0.1, float(window_secs))
		# Convert window seconds to a smoothing factor assuming ~10 fps default
		# alpha ~= 2 / (N + 1); approximate N by window_secs * 10
		approx_n = max(1.0, window_secs * 10.0)
		alpha = 2.0 / (approx_n + 1.0)
		return float(np.clip(alpha, 0.01, 0.5))

	def _load_model_class_names(self) -> Dict[int, str]:
		# Ultralytics models expose names in model.names
		try:
			return {int(i): name for i, name in self.model.names.items()}  # type: ignore[attr-defined]
		except Exception:
			return {i: str(i) for i in range(80)}

	def _send_alert(self, payload: Dict) -> None:
		if not self.alert_config.webhook_url:
			return
		try:
			requests.post(self.alert_config.webhook_url, json=payload, timeout=5)
		except Exception:
			pass

	def _boxes_in_roi(self, xyxy: np.ndarray) -> np.ndarray:
		if xyxy.size == 0:
			return xyxy
		# Filter boxes by center-in-ROI rule to keep performance reasonable
		centers_x = (xyxy[:, 0] + xyxy[:, 2]) / 2.0
		centers_y = (xyxy[:, 1] + xyxy[:, 3]) / 2.0
		centers_x = centers_x.astype(np.int32)
		centers_y = centers_y.astype(np.int32)
		h, w = self.roi_mask.shape
		centers_x = np.clip(centers_x, 0, w - 1)
		centers_y = np.clip(centers_y, 0, h - 1)
		mask_values = self.roi_mask[centers_y, centers_x]
		keep = mask_values > 0
		return xyxy[keep]

	def _approx_occupancy_pixels(self, xyxy: np.ndarray) -> int:
		if xyxy.size == 0:
			return 0
		# Compute summed area of bounding boxes intersected with ROI using fast rasterization
		h, w = self.roi_mask.shape
		accum_mask = np.zeros((h, w), dtype=np.uint8)
		for x1, y1, x2, y2 in xyxy.astype(np.int32):
			x1c = int(np.clip(x1, 0, w - 1))
			y1c = int(np.clip(y1, 0, h - 1))
			x2c = int(np.clip(x2, 0, w - 1))
			y2c = int(np.clip(y2, 0, h - 1))
			accum_mask[y1c:y2c, x1c:x2c] = 255
		intersection = cv2.bitwise_and(accum_mask, self.roi_mask)
		return int(np.count_nonzero(intersection))

	def infer(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, Dict]:
		results = self.model.predict(
			source=frame_bgr,
			conf=self.confidence_threshold,
			classes=VEHICLE_CLASS_IDS,
			verbose=False,
			device=self.device,
		)[0]

		xyxy = results.boxes.xyxy.cpu().numpy() if hasattr(results.boxes, "xyxy") else np.zeros((0, 4), dtype=np.float32)
		cls = results.boxes.cls.cpu().numpy().astype(np.int32) if hasattr(results.boxes, "cls") else np.zeros((0,), dtype=np.int32)
		scores = results.boxes.conf.cpu().numpy() if hasattr(results.boxes, "conf") else np.zeros((0,), dtype=np.float32)

		xyxy = self._boxes_in_roi(xyxy)
		vehicle_count = int(xyxy.shape[0])
		occupancy_pixels = self._approx_occupancy_pixels(xyxy)
		occupancy_percent = 0.0 if self.roi_area_pixels == 0 else (100.0 * occupancy_pixels / float(self.roi_area_pixels))

		smoothed_occupancy = self.ema_occupancy.update(occupancy_percent)
		smoothed_count = self.ema_count.update(float(vehicle_count))

		state = self._determine_state(smoothed_occupancy, smoothed_count)
		maybe_alert = self._maybe_trigger_alert(state, smoothed_occupancy, smoothed_count)

		annotated = self._draw_overlay(frame_bgr.copy(), xyxy, cls, scores, state, smoothed_occupancy, smoothed_count)

		metrics = {
			"vehicle_count": vehicle_count,
			"smoothed_count": smoothed_count,
			"occupancy_percent": occupancy_percent,
			"smoothed_occupancy": smoothed_occupancy,
			"state": state,
			"alert_triggered": maybe_alert,
		}
		return annotated, metrics

	def _determine_state(self, occupancy_percent: float, vehicle_count: float) -> str:
		warning_occ = self.thresholds.occupancy_percent_threshold * self.thresholds.warning_ratio
		warning_cnt = self.thresholds.vehicle_count_threshold * self.thresholds.warning_ratio

		if occupancy_percent >= self.thresholds.occupancy_percent_threshold or vehicle_count >= self.thresholds.vehicle_count_threshold:
			return CongestionState.CONGESTED
		if occupancy_percent >= warning_occ or vehicle_count >= warning_cnt:
			return CongestionState.WARNING
		return CongestionState.NORMAL

	def _maybe_trigger_alert(self, state: str, occ: float, cnt: float) -> bool:
		should_alert = state == CongestionState.CONGESTED or (self.alert_config.alert_on_warning and state == CongestionState.WARNING)
		if not should_alert:
			self.last_state = state
			return False
		current_ts = time.time()
		if self.last_alert_ts is None or (current_ts - self.last_alert_ts) >= float(self.alert_config.min_alert_interval_secs):
			payload = {
				"state": state,
				"occupancy_percent": round(float(occ), 2),
				"vehicle_count": int(cnt),
				"timestamp": int(current_ts),
			}
			self._send_alert(payload)
			self.last_alert_ts = current_ts
			self.last_state = state
			return True
		self.last_state = state
		return False

	def _draw_overlay(
		self,
		frame_bgr: np.ndarray,
		xyxy: np.ndarray,
		cls: np.ndarray,
		scores: np.ndarray,
		state: str,
		smoothed_occupancy: float,
		smoothed_count: float,
	) -> np.ndarray:
		for i, box in enumerate(xyxy.astype(np.int32)):
			x1, y1, x2, y2 = box.tolist()
			class_id = cls[i] if i < len(cls) else -1
			conf = scores[i] if i < len(scores) else 0.0
			label = self.class_names.get(int(class_id), str(class_id))
			cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 170, 255), 2)
			cv2.putText(frame_bgr, f"{label} {conf:.2f}", (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 170, 255), 1, cv2.LINE_AA)

		# ROI rectangle
		contours, _ = cv2.findContours(self.roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
		cv2.drawContours(frame_bgr, contours, -1, (0, 255, 0), 2)
		overlay = frame_bgr.copy()

		# Status banner
		status_color = (0, 200, 0) if state == CongestionState.NORMAL else ((0, 200, 255) if state == CongestionState.WARNING else (0, 0, 255))
		cv2.rectangle(overlay, (0, 0), (360, 70), status_color, -1)
		alpha = 0.25
		frame_bgr = cv2.addWeighted(overlay, alpha, frame_bgr, 1 - alpha, 0)

		cv2.putText(frame_bgr, f"State: {state}", (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
		cv2.putText(frame_bgr, f"Occupancy: {smoothed_occupancy:.1f}%", (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
		cv2.putText(frame_bgr, f"Vehicles: {int(smoothed_count)}", (12, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
		return frame_bgr


def _ensure_tmp_dir() -> str:
	base_dir = os.path.join(tempfile.gettempdir(), "traffic_congestion_app")
	os.makedirs(base_dir, exist_ok=True)
	return base_dir


def _save_uploaded_video(file) -> str:
	tmp_dir = _ensure_tmp_dir()
	file_id = uuid.uuid4().hex
	path = os.path.join(tmp_dir, f"upload_{file_id}.mp4")
	with open(path, "wb") as f:
		f.write(file.read())
	return path


def _probe_first_frame(capture: cv2.VideoCapture) -> Optional[np.ndarray]:
	ok, frame = capture.read()
	if not ok or frame is None:
		return None
	# Rewind if possible
	try:
		capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
	except Exception:
		pass
	return frame


def _open_capture(source_type: str, source_value: Optional[str]) -> Tuple[Optional[cv2.VideoCapture], Optional[str]]:
	if source_type == "Webcam":
		cap = cv2.VideoCapture(0)
		return cap, None
	if source_type == "RTSP/HTTP URL":
		if not source_value:
			return None, "Please provide a valid stream URL"
		cap = cv2.VideoCapture(source_value)
		return cap, None
	if source_type == "Upload Video":
		if not source_value:
			return None, "Please upload a video file"
		cap = cv2.VideoCapture(source_value)
		return cap, None
	return None, "Unsupported source"


def _compute_roi_rect_from_percents(frame_shape: Tuple[int, int, int], top_pct: int, bottom_pct: int, left_pct: int, right_pct: int) -> RoiRect:
	h, w, _ = frame_shape
	top = int(h * (top_pct / 100.0))
	bottom = int(h * (bottom_pct / 100.0))
	left = int(w * (left_pct / 100.0))
	right = int(w * (right_pct / 100.0))
	# Clamp and ensure valid ordering
	top = max(0, min(top, h - 1))
	bottom = max(top + 1, min(bottom, h))
	left = max(0, min(left, w - 1))
	right = max(left + 1, min(right, w))
	return RoiRect(top=top, left=left, bottom=bottom, right=right)


def _render_sidebar() -> Dict:
	st.sidebar.header("Settings")
	st.sidebar.subheader("Source")
	source_type = st.sidebar.selectbox("Input Source", ["Webcam", "RTSP/HTTP URL", "Upload Video"], index=2)
	source_value: Optional[str] = None
	uploaded_file = None
	if source_type == "RTSP/HTTP URL":
		source_value = st.sidebar.text_input("Stream URL (RTSP/HTTP)", value="")
	elif source_type == "Upload Video":
		uploaded_file = st.sidebar.file_uploader("Upload a video file", type=["mp4", "avi", "mov", "mkv"]) 
		if uploaded_file is not None:
			source_value = _save_uploaded_video(uploaded_file)

	st.sidebar.subheader("Model")
	model_size = st.sidebar.selectbox("YOLOv8 Model", ["yolov8n.pt", "yolov8s.pt"], index=0)
	confidence_threshold = st.sidebar.slider("Confidence threshold", min_value=0.1, max_value=0.9, value=0.35, step=0.05)
	device = st.sidebar.selectbox("Device", ["cpu", "cuda" if (hasattr(cv2, "cuda") and hasattr(cv2.cuda, "getCudaEnabledDeviceCount") and cv2.cuda.getCudaEnabledDeviceCount() > 0) else "cpu"], index=0)

	st.sidebar.subheader("Region of Interest")
	roi_top = st.sidebar.slider("Top %", 0, 95, 20, 1)
	roi_bottom = st.sidebar.slider("Bottom %", roi_top + 1, 100, 100, 1)
	roi_left = st.sidebar.slider("Left %", 0, 95, 0, 1)
	roi_right = st.sidebar.slider("Right %", roi_left + 1, 100, 100, 1)

	st.sidebar.subheader("Congestion Thresholds")
	occ_thresh = st.sidebar.slider("Occupancy threshold %", 5, 100, 45, 5)
	count_thresh = st.sidebar.slider("Vehicle count threshold", 1, 100, 15, 1)
	warning_ratio = st.sidebar.slider("Warning ratio", 0.5, 0.99, 0.8, 0.01)

	st.sidebar.subheader("Alerts")
	alert_on_warning = st.sidebar.checkbox("Alert on WARNING state", value=False)
	min_alert_interval_secs = st.sidebar.slider("Minimum alert interval (secs)", 10, 900, 120, 10)
	webhook_url = st.sidebar.text_input("Webhook URL (optional)", value="")

	start_stop = st.sidebar.toggle("Start", value=False)

	return {
		"source_type": source_type,
		"source_value": source_value,
		"model_size": model_size,
		"confidence_threshold": confidence_threshold,
		"device": device,
		"roi_top": roi_top,
		"roi_bottom": roi_bottom,
		"roi_left": roi_left,
		"roi_right": roi_right,
		"occ_thresh": occ_thresh,
		"count_thresh": count_thresh,
		"warning_ratio": warning_ratio,
		"alert_on_warning": alert_on_warning,
		"min_alert_interval_secs": min_alert_interval_secs,
		"webhook_url": webhook_url.strip() or None,
		"start": start_stop,
	}


def main() -> None:
	st.set_page_config(page_title="Traffic Congestion Detection", layout="wide")
	st.title("Traffic Congestion Detection with YOLO")
	st.caption("Optimized urban traffic management with real-time occupancy metrics and custom alerts")

	ui = _render_sidebar()

	status_placeholder = st.empty()
	frame_placeholder = st.empty()
	metrics_placeholder = st.empty()

	if not ui["start"]:
		status_placeholder.info("Toggle Start to begin processing.")
		return

	cap, err = _open_capture(ui["source_type"], ui["source_value"]) 
	if cap is None or not cap.isOpened():
		status_placeholder.error(err or "Failed to open video source")
		return

	first_frame = _probe_first_frame(cap)
	if first_frame is None:
		status_placeholder.error("Unable to read from source")
		cap.release()
		return

	roi_rect = _compute_roi_rect_from_percents(first_frame.shape, ui["roi_top"], ui["roi_bottom"], ui["roi_left"], ui["roi_right"]) 

	thresholds = CongestionThresholds(
		occupancy_percent_threshold=float(ui["occ_thresh"]),
		vehicle_count_threshold=int(ui["count_thresh"]),
		warning_ratio=float(ui["warning_ratio"]),
	)
	alerts = AlertConfig(
		alert_on_warning=bool(ui["alert_on_warning"]),
		min_alert_interval_secs=int(ui["min_alert_interval_secs"]),
		webhook_url=ui["webhook_url"],
	)

	try:
		detector = TrafficCongestionDetector(
			model_name=ui["model_size"],
			confidence_threshold=float(ui["confidence_threshold"]),
			roi_rect=roi_rect,
			frame_shape=first_frame.shape,
			thresholds=thresholds,
			alert_config=alerts,
			device=ui["device"],
		)
	except Exception as e:
		status_placeholder.error(f"Failed to load model: {e}")
		cap.release()
		return

	fps_time = time.time()
	frames_processed = 0

	while True:
		ok, frame = cap.read()
		if not ok or frame is None:
			break

		annotated, metrics = detector.infer(frame)

		frames_processed += 1
		elapsed = time.time() - fps_time
		fps = frames_processed / elapsed if elapsed > 0 else 0.0

		status_placeholder.success(f"State: {metrics['state']} | Vehicles: {int(metrics['smoothed_count'])} | Occupancy: {metrics['smoothed_occupancy']:.1f}% | FPS: {fps:.1f}")
		frame_placeholder.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", use_column_width=True)

		col1, col2, col3, col4 = st.columns(4)
		with col1:
			st.metric("Vehicles", value=int(metrics["smoothed_count"]), delta=int(metrics["vehicle_count"]) - int(metrics["smoothed_count"]))
		with col2:
			st.metric("Occupancy %", value=f"{metrics['smoothed_occupancy']:.1f}", delta=f"{metrics['occupancy_percent'] - metrics['smoothed_occupancy']:.1f}")
		with col3:
			st.metric("Alerts", value="Yes" if metrics["alert_triggered"] else "No")
		with col4:
			st.metric("State", value=metrics["state"])

		# Streamlit needs a tiny sleep to allow UI refresh cadence and avoid max CPU
		time.sleep(0.001)

		# Stop condition will be handled by source end or page rerun
		# Streamlit cannot interrupt a tight while-loop based on sidebar state without a rerun
		pass

	cap.release()
	status_placeholder.info("Processing finished.")


if __name__ == "__main__":
	main()