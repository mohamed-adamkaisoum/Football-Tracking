"""Etape 1 : detection des personnes, sans suivi ni reconnaissance de noms."""
import argparse
import csv
from pathlib import Path
import cv2
from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser()
    p.add_argument('video', type=Path)
    p.add_argument('--output', type=Path, default=Path('outputs/detection.mp4'))
    p.add_argument('--model', default='yolov8s.pt')
    p.add_argument('--seconds', type=float, default=10)
    p.add_argument('--imgsz', type=int, default=1280)
    p.add_argument('--conf', type=float, default=.25)
    a = p.parse_args()
    if not a.video.is_file():
        p.error(f'Video introuvable : {a.video}')
    cap = cv2.VideoCapture(str(a.video))
    writer = None
    try:
        if not cap.isOpened():
            raise RuntimeError('Impossible de lire la video')
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            raise RuntimeError('Frequence video invalide')
        w, h = (int(cap.get(k)) for k in [cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT])
        a.output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(a.output), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError('Impossible de creer la sortie video')
        model = YOLO(a.model)
        with a.output.with_suffix('.csv').open('w', newline='') as f:
            rows = csv.writer(f)
            rows.writerow(['frame', 'time_s', 'x1', 'y1', 'x2', 'y2', 'confidence'])
            i = 0
            while i < max(1, int(a.seconds * fps)):
                ok, frame = cap.read()
                if not ok:
                    break
                result = model.predict(frame, classes=[0], conf=a.conf, imgsz=a.imgsz, device='cpu', verbose=False)[0]
                for box, score in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist()):
                    rows.writerow([i, i / fps, *box, score])
                writer.write(result.plot(font_size=10, line_width=1, labels=False))
                i += 1
        if i == 0:
            raise RuntimeError('Aucune image decodee')
        print(f'{i} images traitees. Video : {a.output}; CSV : {a.output.with_suffix(".csv")}')
    finally:
        cap.release()
        if writer is not None:
            writer.release()

if __name__ == '__main__':
    main()
