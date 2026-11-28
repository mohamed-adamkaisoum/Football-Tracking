"""Suivi a partir du CSV de detect.py : aucune nouvelle inference YOLO."""
import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np
from sort_maison import SortMaison


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('video', type=Path, help='Video ORIGINALE, sans boites')
    p.add_argument('--detections', type=Path, default=Path('outputs/detection.csv'))
    p.add_argument('--output', type=Path, default=Path('outputs/suivi_sort.mp4'))
    p.add_argument('--seconds', type=float, default=5)
    p.add_argument('--iou', type=float, default=.2)
    p.add_argument('--max-age', type=int, default=10)
    p.add_argument('--min-hits', type=int, default=3)
    p.add_argument('--conf', type=float, default=.25)
    a = p.parse_args()
    if a.seconds <= 0 or not 0 <= a.conf <= 1:
        p.error('Duree positive et confiance entre 0 et 1 requises')
    for path in [a.video, a.detections]:
        if not path.is_file():
            p.error(f'Fichier introuvable : {path}')
    outputs = [a.output, a.output.with_suffix('.csv'), a.output.with_suffix('.json')]
    if len({x.resolve() for x in [a.video, a.detections, *outputs]}) != 5:
        p.error('Les chemins des entrees et des sorties doivent etre distincts')
    if any(x.exists() for x in outputs):
        p.error('Une sortie existe deja : choisir un autre --output pour conserver les essais')
    cap = cv2.VideoCapture(str(a.video))
    writer = None
    try:
        if not cap.isOpened():
            p.error('Video illisible')
        fps, total = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0:
            p.error('FPS invalides')
        w, h = int(cap.get(3)), int(cap.get(4))
        detections = defaultdict(list)
        last = -1
        with a.detections.open(newline='', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            required = {'frame','time_s','x1','y1','x2','y2','confidence'}
            if not required.issubset(reader.fieldnames or []):
                p.error('Format CSV incompatible avec detect.py')
            for row in reader:
                frame = int(row['frame'])
                if frame < 0 or frame >= total or abs(float(row['time_s'])-frame/fps) > .01:
                    p.error('CSV incompatible avec la duree ou les FPS de la video')
                last = max(last, frame)
                coords = [float(row[k]) for k in ['x1','y1','x2','y2']]
                score = float(row['confidence'])
                if not np.isfinite([*coords, score]).all() or coords[2] <= coords[0] or coords[3] <= coords[1]:
                    p.error('Valeur de detection invalide')
                if score >= a.conf:
                    detections[frame].append(coords)
        if last < 0:
            p.error('CSV vide : relancer detect.py ou verifier son resultat')
        requested = min(total, max(1, int(round(a.seconds*fps))))
        # Le CSV historique ne contient pas les images sans detection.
        # On ne prolonge jamais le suivi au-dela de sa couverture constatee.
        limit = min(requested, last+1)
        if limit < requested:
            print(f'Attention : limite a {limit} images selon la couverture du CSV.')
        tracker = SortMaison(a.iou, a.max_age, a.min_hits)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(a.output), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w,h))
        if not writer.isOpened():
            raise RuntimeError('Creation de la video impossible')
        observed_ids = set()
        emitted = 0
        with a.output.with_suffix('.csv').open('w', newline='') as f:
            rows = csv.writer(f)
            rows.writerow(['frame','time_s','track_id','x1','y1','x2','y2','status'])
            for frame_id in range(limit):
                ok, image = cap.read()
                if not ok:
                    raise RuntimeError(f'Erreur de decodage a l image {frame_id}')
                tracks = tracker.step(detections[frame_id])
                for t in tracks:
                    coords = t.box()
                    x1,y1,x2,y2 = np.rint(coords).astype(int)
                    color = tuple(int(70+(t.id*k)%185) for k in [47,83,131])
                    cv2.rectangle(image,(x1,y1),(x2,y2),color,2)
                    cv2.putText(image,f'ID {t.id}',(max(0,x1),max(16,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,1,cv2.LINE_AA)
                    if len(t.history)>1:
                        points = np.rint(t.history).astype(np.int32).reshape(-1,1,2)
                        cv2.polylines(image,[points],False,color,1)
                    rows.writerow([frame_id,frame_id/fps,t.id,*coords,'observed'])
                    observed_ids.add(t.id)
                    emitted += 1
                cv2.putText(image,f'SORT maison | frame {frame_id} | visibles {len(tracks)}', (15,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2,cv2.LINE_AA)
                writer.write(image)
        summary = dict(frames=limit,fps=fps,seconds=limit/fps,
                       ids_created=tracker.next_id-1,confirmed_ids_observed=len(observed_ids),
                       track_rows=emitted,parameters=dict(iou=a.iou,max_age=a.max_age,min_hits=a.min_hits,confidence=a.conf),
                       source_video=str(a.video),detections_csv=str(a.detections),
                       note='Ces compteurs ne sont ni HOTA, ni IDF1, ni des changements identite mesures. Pas de verite terrain.')
        a.output.with_suffix('.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        print(f'Termine : {a.output}\n{limit} images, {len(observed_ids)} identifiants confirmes observes.')
    finally:
        cap.release()
        if writer is not None:
            writer.release()

if __name__ == '__main__':
    main()
