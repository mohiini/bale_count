import cv2, os, json, time
from ultralytics import YOLO

class BaleDetectionProcessor:
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        self.conf_thresh = 0.30
        self.result_file = "static/results/bale_count.json"
        os.makedirs(os.path.dirname(self.result_file), exist_ok=True)
        self._init_json()

    def _init_json(self):
        if not os.path.exists(self.result_file):
            with open(self.result_file, "w") as f:
                json.dump({"last_update": "", "total_bales": 0}, f, indent=4)

    def _update_json(self, total):
        with open(self.result_file, "w") as f:
            json.dump({
                "last_update": time.strftime("%Y-%m-%d %H:%M:%S"),
                "total_bales": total
            }, f, indent=4)

    def process_video_frame(self, frame):
        results = self.model(frame, conf=self.conf_thresh, verbose=False)[0]
        count = 0
        for det in results.boxes:
            conf = float(det.conf[0])
            if conf < self.conf_thresh:
                continue
            x1, y1, x2, y2 = map(int, det.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{conf:.2f}", (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            count += 1

        self._update_json(count)
        cv2.putText(frame, f"Total Bales: {count}", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        return frame

    def generate_frames(self, video_source):
        cap = cv2.VideoCapture(video_source)
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            annotated = self.process_video_frame(frame)
            _, buffer = cv2.imencode('.jpg', annotated)
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' +
                   buffer.tobytes() + b'\r\n')
        cap.release()

    def process_single_image(self, inp, out):
        frame = cv2.imread(inp)
        if frame is None:
            return 0
        results = self.model(frame, conf=self.conf_thresh, verbose=False)[0]
        count = 0
        for det in results.boxes:
            conf = float(det.conf[0])
            if conf < self.conf_thresh:
                continue
            x1, y1, x2, y2 = map(int, det.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{conf:.2f}", (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            count += 1

        cv2.putText(frame, f"Total Bales: {count}", (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.imwrite(out, frame)
        self._update_json(count)
        return count