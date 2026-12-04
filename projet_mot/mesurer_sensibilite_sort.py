"""Mesure l’effet de l’IoU et de max_age sur SORT, à détections YOLO constantes."""

import argparse
from configparser import ConfigParser
from contextlib import ExitStack
import csv
from pathlib import Path

from PIL import Image

from evaluer_mot17 import calculer_scores, ligne_mot
from sort_maison import SortMaison


REGLAGES = ((0.10, 10), (0.20, 10), (0.30, 10), (0.20, 5), (0.20, 20))
SEQUENCE = "MOT17-09-FRCNN"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--trackeval", type=Path, required=True)
    parser.add_argument("--sortie", type=Path, default=Path(__file__).parent / "outputs" / "sensibilite_sort")
    args = parser.parse_args()

    dossier = args.train / SEQUENCE
    sortie_trackers = args.sortie / "trackers"
    sortie_scores = args.sortie / "resultats"
    if not (args.trackeval / "scripts" / "run_mot_challenge.py").is_file():
        parser.error("Clone TrackEval introuvable.")
    config = ConfigParser()
    if not config.read(dossier / "seqinfo.ini", encoding="utf-8-sig") or not (dossier / "gt" / "gt.txt").is_file():
        parser.error(f"Vérifiez le dossier de la séquence : {dossier}")
    seq = config["Sequence"]
    nombre = seq.getint("seqLength")

    from ultralytics import YOLO

    modele = YOLO("yolo11n.pt")
    personnes = [indice for indice, nom in modele.names.items() if nom.lower() == "person"]
    noms = [f"SORT_iou{iou:.2f}_age{age}" for iou, age in REGLAGES]
    trackers = [SortMaison(iou_threshold=iou, max_age=age, min_hits=3) for iou, age in REGLAGES]
    with ExitStack() as fichiers:
        ecrivains = []
        for nom in noms:
            chemin = sortie_trackers / nom / "data" / f"{SEQUENCE}.txt"
            chemin.parent.mkdir(parents=True, exist_ok=True)
            ecrivains.append(csv.writer(fichiers.enter_context(chemin.open("w", newline="", encoding="utf-8"))))
        for numero in range(1, nombre + 1):
            chemin = dossier / seq["imDir"] / f"{numero:06d}{seq['imExt']}"
            with Image.open(chemin) as image:
                originale = image.convert("RGB")
            detections = modele.predict(
                source=originale, classes=personnes, conf=0.10, imgsz=1280, device="cpu", verbose=False,
            )[0].boxes.cpu().numpy()
            boites = detections[detections.conf > 0.25].xyxy
            for tracker, ecrire in zip(trackers, ecrivains):
                for piste in tracker.step(boites):
                    ecrire.writerow(ligne_mot(numero, piste.id, piste.box(), -1))
            if numero % 100 == 0 or numero == nombre:
                print(f"{SEQUENCE} — {numero}/{nombre}", flush=True)

    calculer_scores(args.trackeval, args.train, [SEQUENCE], sortie_trackers, sortie_scores, trackers=noms)
    chemin = args.sortie / "comparatif.csv"
    colonnes = ["HOTA", "IDF1", "MOTA", "IDSW", "AssA", "DetA", "CLR_FP", "CLR_FN"]
    with chemin.open("w", newline="", encoding="utf-8") as fichier:
        ecrire = csv.writer(fichier)
        ecrire.writerow(["iou", "max_age", *colonnes])
        for (iou, age), nom in zip(REGLAGES, noms):
            entete, valeurs = (sortie_scores / nom / "pedestrian_summary.txt").read_text().splitlines()
            scores = dict(zip(entete.split(), valeurs.split()))
            ecrire.writerow([iou, age, *(scores[colonne] for colonne in colonnes)])
    print(f"Comparatif : {chemin}")


if __name__ == "__main__":
    main()
