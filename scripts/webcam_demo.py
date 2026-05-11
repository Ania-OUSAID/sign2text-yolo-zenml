import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
import argparse
import cv2
from ultralytics import YOLO
from src.utils.sequence import SlidingVoteInterpreter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='runs/detect/sign2text_asl/weights/best.pt')
    parser.add_argument('--cam', type=int, default=0)
    args = parser.parse_args()

    model = YOLO(args.model)
    vote = SlidingVoteInterpreter(window_size=12, min_confidence_ratio=0.6)
    cap = cv2.VideoCapture(args.cam)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        results = model.predict(frame, conf=0.25, verbose=False)
        label = None
        annotated = results[0].plot()
        if results[0].boxes is not None and len(results[0].boxes) > 0:
            best_idx = int(results[0].boxes.conf.argmax())
            cls_id = int(results[0].boxes.cls[best_idx])
            label = model.names[cls_id]
        stable = vote.update(label) if label else None
        if stable:
            cv2.putText(annotated, f'Traduction: {stable}', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2)
        cv2.imshow('Sign2Text ASL', annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
