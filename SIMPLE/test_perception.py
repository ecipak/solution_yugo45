from pathlib import Path
import json

import cv2

from perception_risk_module import PerceptionRiskModule


# ---------------------------------------------------------------------
# Set these paths
# ---------------------------------------------------------------------
MODEL_PATH = "yolo_carla_best.pt"

# Change this to one of your saved frame folders
FRAMES_DIR = Path("frames/run_20260510_100458")

OUTPUT_DIR = Path("perception_debug")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_FILE = OUTPUT_DIR / "perception_summary.jsonl"


def draw_debug(frame, output):
    annotated = frame.copy()

    # Draw ego danger zone
    ego_box = output.get("ego_box")
    if ego_box is not None:
        x1, y1, x2, y2 = map(int, ego_box)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 255, 0), 2)
        cv2.putText(
            annotated,
            "ego_zone",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2,
        )

    # Draw detections and predicted boxes
    for det in output.get("detections", []):
        bbox = det.get("bbox")
        pred_box = det.get("pred_box")

        if bbox is not None:
            x1, y1, x2, y2 = map(int, bbox)
            label = f"{det.get('class', '?')} id={det.get('track_id')}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                annotated,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )

        if pred_box is not None:
            px1, py1, px2, py2 = map(int, pred_box)
            cv2.rectangle(annotated, (px1, py1), (px2, py2), (0, 0, 255), 2)
            cv2.putText(
                annotated,
                "pred",
                (px1, max(20, py1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2,
            )

    # Summary text
    text_lines = [
        f"best_action: {output.get('best_action')}",
        f"danger: {output.get('danger')}",
        f"max_ego_iou: {output.get('max_ego_iou', 0.0):.3f}",
        f"avg_pred_iou: {output.get('avg_prediction_iou')}",
        f"detections: {len(output.get('detections', []))}",
    ]

    y = 25
    for line in text_lines:
        cv2.putText(
            annotated,
            line,
            (15, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        y += 24

    return annotated


def make_summary_safe(output):
    # Do not save the Ultralytics results object into JSON
    return {
        "best_action": output.get("best_action"),
        "action_risks": output.get("action_risks"),
        "detections": output.get("detections"),
        "avg_prediction_iou": output.get("avg_prediction_iou"),
        "ego_box": output.get("ego_box"),
        "max_ego_iou": output.get("max_ego_iou"),
        "danger": output.get("danger"),
        "danger_threshold": output.get("danger_threshold"),
        "danger_objects": output.get("danger_objects"),
    }


def main():
    image_paths = sorted(
        list(FRAMES_DIR.glob("*.jpg"))
        + list(FRAMES_DIR.glob("*.png"))
    )

    if not image_paths:
        raise FileNotFoundError(f"No images found in {FRAMES_DIR}")

    # Because your stored images are every 5th simulator frame:
    # predict_ahead=1 here ~= 5 simulator frames ahead.
    module = PerceptionRiskModule(
        model_path=MODEL_PATH,
        conf=0.10,
        imgsz=960,
        predict_ahead=1,
        min_history=5,
        max_history=10,
    )

    with SUMMARY_FILE.open("w", encoding="utf-8") as f:
        for idx, image_path in enumerate(image_paths):
            frame = cv2.imread(str(image_path))

            if frame is None:
                print(f"[SKIP] Could not read {image_path}")
                continue

            output = module.process_frame(frame)

            print(
                f"[{idx:04d}] {image_path.name} | "
                f"best={output['best_action']} | "
                f"danger={output['danger']} | "
                f"max_ego_iou={output['max_ego_iou']:.3f} | "
                f"dets={len(output['detections'])} | "
                f"avg_pred_iou={output['avg_prediction_iou']}"
            )

            annotated = draw_debug(frame, output)
            out_path = OUTPUT_DIR / image_path.name
            cv2.imwrite(str(out_path), annotated)

            summary = {
                "frame": image_path.name,
                **make_summary_safe(output),
            }
            f.write(json.dumps(summary) + "\n")

    print(f"\nSaved annotated frames to: {OUTPUT_DIR}")
    print(f"Saved summary file to:     {SUMMARY_FILE}")


if __name__ == "__main__":
    main()