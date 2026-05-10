# perception_risk_module.py

import numpy as np

from yolov8n import YOLOPerception
from risk_engine import compute_action_risk, compute_ego_danger, box_iou


class BoxKalmanFilter:
    def __init__(self, cx, cy, w, h, vx, vy, vw, vh):
        self.x = np.array(
            [[cx], [cy], [w], [h], [vx], [vy], [vw], [vh]],
            dtype=np.float32
        )

        dt = 1.0

        self.F = np.array([
            [1,0,0,0,dt,0,0,0],
            [0,1,0,0,0,dt,0,0],
            [0,0,1,0,0,0,dt,0],
            [0,0,0,1,0,0,0,dt],
            [0,0,0,0,1,0,0,0],
            [0,0,0,0,0,1,0,0],
            [0,0,0,0,0,0,1,0],
            [0,0,0,0,0,0,0,1],
        ], dtype=np.float32)

        self.H = np.array([
            [1,0,0,0,0,0,0,0],
            [0,1,0,0,0,0,0,0],
            [0,0,1,0,0,0,0,0],
            [0,0,0,1,0,0,0,0],
        ], dtype=np.float32)

        self.P = np.eye(8, dtype=np.float32) * 10.0
        self.Q = np.eye(8, dtype=np.float32) * 0.01
        self.R = np.eye(4, dtype=np.float32) * 5.0
        self.I = np.eye(8, dtype=np.float32)

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x

    def update(self, z):
        z = np.array(z, dtype=np.float32).reshape(4, 1)

        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y
        self.P = (self.I - K @ self.H) @ self.P

        return self.x

    def predict_k_steps(self, k):
        future_x = self.x.copy()
        for _ in range(k):
            future_x = self.F @ future_x
        return future_x


class PerceptionRiskModule:
    def __init__(
        self,
        model_path="yolov8n.pt",
        conf=0.10,
        imgsz=640,
        predict_ahead=1,
        min_history=5,
        max_history=10,
    ):
        self.perception = YOLOPerception(
            model_path=model_path,
            conf=conf,
            imgsz=imgsz,
            allowed_classes={
                "person", "bicycle", "car", "motorcycle", "bus", "truck"
            }
        )

        self.trackable_classes = {
            "car", "truck", "bus", "motorcycle", "bicycle", "person"
        }

        self.track_history = {}
        self.kalman_filters = {}
        self.pending_predictions = {}
        self.iou_scores = []

        self.frame_idx = 0

        self.predict_ahead = predict_ahead
        self.min_history = min_history
        self.max_history = max_history

    def update_tracks_and_predict(self, detections):
        target_frame = self.frame_idx + self.predict_ahead

        for det in detections:
            if det["class"] not in self.trackable_classes:
                continue

            track_id = det.get("track_id")
            if track_id is None:
                continue

            x1, y1, x2, y2 = det["bbox"]

            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            w = x2 - x1
            h = y2 - y1

            if track_id not in self.track_history:
                self.track_history[track_id] = []

            self.track_history[track_id].append((cx, cy, w, h))

            if len(self.track_history[track_id]) > self.max_history:
                self.track_history[track_id] = self.track_history[track_id][-self.max_history:]

            history = self.track_history[track_id]

            if len(history) < self.min_history:
                continue

            if track_id not in self.kalman_filters:
                cx1, cy1, w1, h1 = history[0]
                cxN, cyN, wN, hN = history[-1]

                vx = (cxN - cx1) / (len(history) - 1)
                vy = (cyN - cy1) / (len(history) - 1)
                vw = (wN - w1) / (len(history) - 1)
                vh = (hN - h1) / (len(history) - 1)

                self.kalman_filters[track_id] = BoxKalmanFilter(
                    cxN, cyN, wN, hN, vx, vy, vw, vh
                )

            kf = self.kalman_filters[track_id]

            kf.predict()
            kf.update([cx, cy, w, h])

            future_state = kf.predict_k_steps(self.predict_ahead)

            future_cx = future_state[0, 0]
            future_cy = future_state[1, 0]
            future_w = future_state[2, 0]
            future_h = future_state[3, 0]

            det["pred_box"] = [
                int(future_cx - future_w / 2),
                int(future_cy - future_h / 2),
                int(future_cx + future_w / 2),
                int(future_cy + future_h / 2),
            ]

            if target_frame not in self.pending_predictions:
                self.pending_predictions[target_frame] = []

            self.pending_predictions[target_frame].append({
                "track_id": track_id,
                "pred_box": det["pred_box"],
                "source_frame": self.frame_idx,
            })

        return detections

    def evaluate_old_predictions(self, detections):
        if self.frame_idx not in self.pending_predictions:
            return

        for prediction in self.pending_predictions[self.frame_idx]:
            pred_track_id = prediction["track_id"]
            pred_box = prediction["pred_box"]

            for det in detections:
                if det.get("track_id") == pred_track_id:
                    true_box = det["bbox"]
                    iou = box_iou(pred_box, true_box)
                    self.iou_scores.append(iou)
                    break

        del self.pending_predictions[self.frame_idx]

    def process_frame(self, frame):
        detections, results = self.perception.detect_and_track(frame)

        self.evaluate_old_predictions(detections)

        detections = self.update_tracks_and_predict(detections)

        frame_h, frame_w = frame.shape[:2]

        best_action, action_risks = compute_action_risk(
            detections=detections,
            frame_w=frame_w,
            frame_h=frame_h,
        )
        danger_data = compute_ego_danger(
            detections=detections,
            frame_w=frame_w,
            frame_h=frame_h,
        )

        self.frame_idx += 1

        return {
            "best_action": best_action,
            "action_risks": action_risks,
            "detections": detections,
            "results": results,
            "avg_prediction_iou": (
                sum(self.iou_scores) / len(self.iou_scores)
                if len(self.iou_scores) > 0 else None
            ),

            "ego_box": danger_data["ego_box"],
            "max_ego_iou": danger_data["max_ego_iou"],
            "danger": danger_data["danger"],
            "danger_threshold": danger_data["danger_threshold"],
            "danger_objects": danger_data["danger_objects"],
        }