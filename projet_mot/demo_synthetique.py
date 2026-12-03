"""Deux objets artificiels : comprendre le suivi avant les donnees reelles.
Les detections sont inventees pour cette demonstration, pas produites par YOLO.
La reference connue sert uniquement a verifier ce petit scenario simple.
"""
import csv
from pathlib import Path
from sort_maison import SortMaison, iou_matrix


def main():
    tracker = SortMaison(iou_threshold=.2, max_age=3, min_hits=2)
    target = Path(__file__).resolve().parent / 'outputs' / 'demo_synthetique.csv'
    target.parent.mkdir(exist_ok=True)
    expected_ids = {}
    print('Objets artificiels A et B. A non detecte aux images 8 et 9.')
    print('Les noms A/B servent a la verification, jamais a l association.')
    with target.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', 'objet_reference', 'track_id', 'x1', 'y1', 'x2', 'y2'])
        for frame in range(1, 21):
            refs = {'A': [10+2*frame, 20, 30+2*frame, 60],
                    'B': [180-2*frame, 100, 200-2*frame, 140]}
            names = [name for name in refs if not (name == 'A' and frame in (8, 9))]
            if frame % 2 == 0:
                names.reverse()  # L'ordre des detections ne definit pas l'identite.
            tracks = tracker.step([refs[name] for name in names])
            labels = []
            for t in tracks:
                box = t.box()
                overlaps = iou_matrix([box], [refs[name] for name in names])[0]
                idx = int(overlaps.argmax())
                name = names[idx]
                if overlaps[idx] < .5:
                    raise RuntimeError('La demonstration a perdu une association attendue')
                expected_ids.setdefault(name, t.id)
                if expected_ids[name] != t.id:
                    raise RuntimeError(f'Identifiant modifie pour {name}')
                writer.writerow([frame, name, t.id, *box])
                labels.append(f'{name}=ID {t.id}')
            print(f'Image {frame:02d} | detections={len(names)} | ' + ', '.join(labels))
    print(f'\nCSV genere : {target}')
    print('Scenario simple verifie : ID de A conserve apres sa courte disparition.')
    print('Cela ne prouve pas la robustesse aux croisements et ne mesure pas HOTA/IDF1.')


if __name__ == '__main__':
    main()
