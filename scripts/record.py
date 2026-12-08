"""Record labeled webcam landmarks. Keys: 1-9 select gesture, r toggles capture, q quits."""
import argparse, csv, os, sys, time
import cv2
import mediapipe as mp

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
from src.features import feature_columns, landmarks_to_features

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True, help="Stable ID, e.g. student_a; never use names")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--labels", default="open,palm,fist,point,thumbs_up")
    args = ap.parse_args()
    labels = args.labels.split(",")
    os.makedirs("data/recordings", exist_ok=True)
    filename = "data/recordings/{}_{}.csv".format(args.subject, time.strftime("%Y%m%d_%H%M%S"))
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened(): raise RuntimeError("Could not open webcam; check --camera and Windows camera permission")
    hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=1,
             model_complexity=0, min_detection_confidence=0.55, min_tracking_confidence=0.5)
    columns = ["subject", "label", "session", "frame", "time_s"] + feature_columns()
    session, frame_id, label_id, recording, n = time.strftime("%Y%m%d_%H%M%S"), 0, 0, False, 0
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns); writer.writeheader()
        while True:
            ok, frame = cap.read()
            if not ok: break
            frame_id += 1
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)
            label = labels[label_id]
            if recording and result.multi_hand_landmarks:
                feat = landmarks_to_features(result.multi_hand_landmarks[0])
                row = {"subject": args.subject, "label": label, "session": session,
                       "frame": frame_id, "time_s": time.time()}
                row.update(dict(zip(feature_columns(), feat.tolist())))
                writer.writerow(row); n += 1
            if result.multi_hand_landmarks:
                mp.solutions.drawing_utils.draw_landmarks(frame, result.multi_hand_landmarks[0], mp.solutions.hands.HAND_CONNECTIONS)
            status = "RECORDING" if recording else "PAUSED"
            cv2.putText(frame, "{} | {} | {} frames | 1-{} select, R record, Q quit".format(status, label, n, len(labels)),
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .55, (30, 240, 30), 2)
            cv2.imshow("Gesture Interface - recorder", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"): break
            if key == ord("r"): recording = not recording
            if ord("1") <= key <= ord("9") and key - ord("1") < len(labels):
                label_id = key - ord("1"); recording = False
    cap.release(); hands.close(); cv2.destroyAllWindows()
    print("Saved {} labeled frames to {}".format(n, filename))

if __name__ == "__main__": main()
