"""Exporte SORT et ByteTrack sur des scènes MOT17 complètes, puis lance TrackEval."""

import argparse
from configparser import ConfigParser
import csv
from pathlib import Path
import sys
from unittest.mock import patch

from PIL import Image

from sort_maison import SortMaison


def ligne_mot(numero, identifiant, boite, score):
    x1, y1, x2, y2 = map(float, boite)
    # Seule l'origine change de base. Les différences restent des dimensions.
    return [numero, identifiant, x1 + 1, y1 + 1, x2 - x1, y2 - y1, score, -1, -1, -1]


def exporter_sequence(dossier, sorties, detecteur, personnes, appareil, configuration_byte):
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace

    config = ConfigParser()
    config.read(dossier / "seqinfo.ini", encoding="utf-8-sig")
    sequence = config["Sequence"]
    nombre = sequence.getint("seqLength")
    repertoire_images = dossier / sequence["imDir"]
    extension = sequence["imExt"]
    sort = SortMaison(iou_threshold=0.2, max_age=10, min_hits=3)
    byte = BYTETracker(IterableSimpleNamespace(**configuration_byte))
    sort_txt, byte_txt = (
        sorties / nom / "data" / f"{dossier.name}.txt" for nom in ("SORT", "ByteTrack")
    )
    for chemin in (sort_txt, byte_txt):
        chemin.parent.mkdir(parents=True, exist_ok=True)
    with sort_txt.open("w", newline="", encoding="utf-8") as f_sort, byte_txt.open(
        "w", newline="", encoding="utf-8"
    ) as f_byte:
        ecrire_sort = csv.writer(f_sort)
        ecrire_byte = csv.writer(f_byte)
        for numero in range(1, nombre + 1):
            with Image.open(repertoire_images / f"{numero:06d}{extension}") as image:
                originale = image.convert("RGB")
            boites = detecteur.predict(
                source=originale, classes=personnes, imgsz=1280, device=appareil,
                conf=configuration_byte["track_low_thresh"], verbose=False,
            )[0].boxes.cpu().numpy()
            for piste in sort.step(boites[boites.conf > 0.25].xyxy):
                ecrire_sort.writerow(ligne_mot(numero, piste.id, piste.box(), -1))
            for x1, y1, x2, y2, ident, score, _, _ in byte.update(boites):
                ecrire_byte.writerow(ligne_mot(numero, int(ident), (x1, y1, x2, y2), float(score)))
            if numero % 100 == 0 or numero == nombre:
                print(f"{dossier.name} — {numero}/{nombre}", flush=True)


def calculer_scores(clone, train, sequences, sorties, resultats, trackers=("SORT", "ByteTrack")):
    import numpy as np

    sys.path.insert(0, str(clone.resolve()))
    import trackeval

    configuration = {
        "GT_FOLDER": str(train.resolve()),
        "TRACKERS_FOLDER": str(sorties.resolve()),
        "OUTPUT_FOLDER": str(resultats.resolve()),
        "SKIP_SPLIT_FOL": True,
        "BENCHMARK": "MOT17",
        "SPLIT_TO_EVAL": "train",
        "SEQ_INFO": dict.fromkeys(sequences),
        "TRACKERS_TO_EVAL": list(trackers),
        "DO_PREPROC": True,
    }
    # Le commit TrackEval utilise encore les anciens alias NumPy des types Python.
    with patch.multiple(np, create=True, float=float, int=int):
        dataset = trackeval.datasets.MotChallenge2DBox(configuration)
        evaluateur = trackeval.Evaluator({"PLOT_CURVES": False, "LOG_ON_ERROR": None})
        evaluateur.evaluate(
            [dataset], [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True, help="Dossier train de MOT17")
    parser.add_argument("--trackeval", type=Path, required=True, help="Clone de TrackEval")
    parser.add_argument("--sequences", nargs="+", default=["MOT17-02-FRCNN", "MOT17-10-FRCNN"])
    parser.add_argument("--modele", default="yolo11n.pt")
    parser.add_argument("--appareil", default="cpu")
    parser.add_argument("--sortie", type=Path, default=Path(__file__).parent / "outputs" / "evaluation_mot17")
    parser.add_argument("--reutiliser-exports", action="store_true", help="Relance TrackEval sur les exports déjà présents")
    args = parser.parse_args()
    script = args.trackeval / "scripts" / "run_mot_challenge.py"
    if not script.is_file():
        parser.error(f"Script TrackEval introuvable : {script}")
    scenes = set()
    for nom in args.sequences:
        if not nom.startswith("MOT17-") or Path(nom).name != nom:
            parser.error(f"Nom de séquence MOT17 invalide : {nom}")
        scene = nom.rsplit("-", 1)[0]
        if scene in scenes:
            parser.error(f"Une seule variante par scène : {scene}")
        scenes.add(scene)
        dossier = args.train / nom
        for chemin in (dossier / "seqinfo.ini", dossier / "gt" / "gt.txt"):
            if not chemin.is_file():
                parser.error(f"Fichier introuvable : {chemin}")

    sorties = args.sortie / "trackers"
    if not args.reutiliser_exports:
        from ultralytics import YOLO
        from ultralytics.utils import ROOT, YAML

        detecteur = YOLO(args.modele)
        if detecteur.task != "detect":
            parser.error("Choisissez un modèle YOLO de détection.")
        personnes = [indice for indice, nom in detecteur.names.items() if nom.lower() == "person"]
        if not personnes:
            parser.error("Le modèle doit contenir une classe nommée person.")
        configuration_byte = YAML.load(ROOT / "cfg" / "trackers" / "bytetrack.yaml")
        for nom in args.sequences:
            exporter_sequence(args.train / nom, sorties, detecteur, personnes, args.appareil, configuration_byte)

    calculer_scores(args.trackeval, args.train, args.sequences, sorties, args.sortie / "resultats")


if __name__ == "__main__":
    main()
