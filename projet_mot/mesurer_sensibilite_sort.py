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
SEQUENCES_REGLAGE = ("MOT17-09-FRCNN",)
SEQUENCES_VERIFICATION = ("MOT17-02-FRCNN", "MOT17-10-FRCNN")
REGLAGES_VERIFICATION = ((0.20, 10), (0.30, 10))
METRIQUES = ("HOTA", "IDF1", "MOTA", "IDSW", "AssA", "DetA", "CLR_FP", "CLR_FN")


def exporter_sequence(dossier, seq, modele, personnes, reglages, noms, sortie_trackers):
    nombre = seq.getint("seqLength")
    trackers = [SortMaison(iou_threshold=iou, max_age=age, min_hits=3) for iou, age in reglages]
    with ExitStack() as fichiers:
        ecrivains = []
        for nom in noms:
            chemin = sortie_trackers / nom / "data" / f"{dossier.name}.txt"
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
                print(f"{dossier.name} — {numero}/{nombre}", flush=True)

def comparer_reglages(sortie, sequences, reglages, noms):
    sortie_scores = sortie / "resultats"
    chemin = sortie / "comparatif.csv"
    with chemin.open("w", newline="", encoding="utf-8") as fichier:
        ecrire = csv.writer(fichier)
        if len(sequences) == 1:
            ecrire.writerow(["iou", "max_age", *METRIQUES])
            for (iou, age), nom in zip(reglages, noms):
                entete, valeurs = (sortie_scores / nom / "pedestrian_summary.txt").read_text().splitlines()
                scores = dict(zip(entete.split(), valeurs.split()))
                ecrire.writerow([iou, age, *(scores[metrique] for metrique in METRIQUES)])
        else:
            ecrire.writerow(["sequence", "iou", "max_age", *METRIQUES])
            for (iou, age), nom in zip(reglages, noms):
                detail = sortie_scores / nom / "pedestrian_detailed.csv"
                with detail.open(newline="", encoding="utf-8") as entree:
                    for ligne in csv.DictReader(entree):
                        if not ligne["seq"]:
                            continue
                        # TrackEval stocke les ratios détaillés entre 0 et 1.
                        pourcentages = [
                            round(100 * float(ligne[cle]), 4)
                            for cle in ("HOTA___AUC", "IDF1", "MOTA")
                        ]
                        ecrire.writerow([
                            ligne["seq"], iou, age, *pourcentages, ligne["IDSW"],
                            round(100 * float(ligne["AssA___AUC"]), 4),
                            round(100 * float(ligne["DetA___AUC"]), 4),
                            ligne["CLR_FP"], ligne["CLR_FN"],
                        ])
    print(f"Comparatif : {chemin}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--trackeval", type=Path, required=True)
    parser.add_argument("--sortie", type=Path)
    parser.add_argument("--verification", action="store_true", help="Compare les seuils 0,20 et 0,30 sur MOT17-02 et 10")
    args = parser.parse_args()

    sequences = SEQUENCES_VERIFICATION if args.verification else SEQUENCES_REGLAGE
    reglages = REGLAGES_VERIFICATION if args.verification else REGLAGES
    dossier_sortie = "verification_sort" if args.verification else "sensibilite_sort"
    sortie = args.sortie or Path(__file__).parent / "outputs" / dossier_sortie
    sortie_trackers = sortie / "trackers"
    if not (args.trackeval / "scripts" / "run_mot_challenge.py").is_file():
        parser.error("Clone TrackEval introuvable.")
    configurations = {}
    for nom in sequences:
        dossier = args.train / nom
        config = ConfigParser()
        if not config.read(dossier / "seqinfo.ini", encoding="utf-8-sig") or not (dossier / "gt" / "gt.txt").is_file():
            parser.error(f"Vérifiez le dossier de la séquence : {dossier}")
        configurations[nom] = config["Sequence"]

    from ultralytics import YOLO

    modele = YOLO("yolo11n.pt")
    personnes = [indice for indice, nom in modele.names.items() if nom.lower() == "person"]
    noms = [f"SORT_iou{iou:.2f}_age{age}" for iou, age in reglages]
    for nom in sequences:
        exporter_sequence(args.train / nom, configurations[nom], modele, personnes, reglages, noms, sortie_trackers)

    calculer_scores(args.trackeval, args.train, sequences, sortie_trackers, sortie / "resultats", trackers=noms)
    comparer_reglages(sortie, sequences, reglages, noms)


if __name__ == "__main__":
    main()
