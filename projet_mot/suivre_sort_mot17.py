"""Suit les personnes détectées par YOLO sur un extrait MOT17."""

import argparse
from configparser import ConfigParser
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from comparer_yolo_mot17 import tracer_boite
from sort_maison import SortMaison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", type=Path, required=True)
    parser.add_argument("--debut", type=int, default=1, help="Première image MOT17")
    parser.add_argument("--nombre", type=int, default=60, help="Nombre d’images consécutives")
    parser.add_argument("--modele", default="yolo11n.pt")
    parser.add_argument("--confiance", type=float, default=0.25)
    parser.add_argument("--taille", type=int, default=1280)
    parser.add_argument("--appareil", default="cpu")
    parser.add_argument("--iou", type=float, default=0.2)
    parser.add_argument("--max-age", type=int, default=10)
    parser.add_argument("--min-hits", type=int, default=3)
    parser.add_argument("--bytetrack", action="store_true", help="Comparaison côte à côte")
    parser.add_argument("--sortie", type=Path, default=Path(__file__).parent / "outputs")
    args = parser.parse_args()
    if not 0 < args.confiance <= 1 or args.taille < 1:
        parser.error("La confiance doit être dans ]0, 1] et la taille doit être positive.")
    try:
        tracker = SortMaison(iou_threshold=args.iou, max_age=args.max_age, min_hits=args.min_hits)
    except ValueError as erreur:
        parser.error(str(erreur))

    config = ConfigParser()
    if not config.read(args.sequence / "seqinfo.ini", encoding="utf-8-sig"):
        parser.error("seqinfo.ini est introuvable.")
    sequence = config["Sequence"]
    fin = args.debut + args.nombre - 1
    if not 1 <= args.debut <= fin <= sequence.getint("seqLength"):
        parser.error("L’intervalle doit être compris dans la séquence.")
    dimensions = (sequence.getint("imWidth"), sequence.getint("imHeight"))
    fps = sequence.getint("frameRate")
    dossier_images = args.sequence / sequence["imDir"]
    images = [
        dossier_images / f"{numero:06d}{sequence['imExt']}"
        for numero in range(args.debut, fin + 1)
    ]
    for chemin in images:
        if not chemin.is_file():
            parser.error(f"Image introuvable : {chemin}")

    import cv2
    import numpy as np
    from ultralytics import YOLO

    confiance_yolo = args.confiance
    if args.bytetrack:
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import ROOT, YAML, IterableSimpleNamespace

        regles = YAML.load(ROOT / "cfg" / "trackers" / "bytetrack.yaml")
        confiance_yolo = regles["track_low_thresh"]
        if args.confiance < confiance_yolo:
            parser.error(f"En mode comparaison, le seuil SORT doit être au moins {confiance_yolo:g}.")
        byte = BYTETracker(IterableSimpleNamespace(**regles))
        # Témoin pour isoler l’effet des boîtes faibles, tous les autres réglages identiques.
        byte_fort = BYTETracker(IterableSimpleNamespace(**regles))

    modele = YOLO(args.modele)
    if modele.task != "detect":
        parser.error("Choisissez un modèle YOLO de détection.")
    personnes = [indice for indice, nom in modele.names.items() if nom.lower() == "person"]
    if not personnes:
        parser.error("Le modèle doit contenir une classe nommée person.")

    args.sortie.mkdir(parents=True, exist_ok=True)
    nom = f"sort_{args.sequence.resolve().name}_{args.debut:06d}_{fin:06d}"
    dimensions_video = dimensions
    if args.bytetrack:
        nom = "comparaison_" + nom + "_bytetrack"
        dimensions_video = (dimensions[0] * 2, dimensions[1])
    chemin_video = args.sortie / f"{nom}.mp4"
    chemin_csv = args.sortie / f"{nom}.csv"
    video = cv2.VideoWriter(
        str(chemin_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, dimensions_video,
    )
    if not video.isOpened():
        video.release()
        raise RuntimeError(f"Impossible d’ouvrir la vidéo de sortie : {chemin_video}")

    police = ImageFont.load_default(size=20)
    try:
        with chemin_csv.open("w", newline="", encoding="utf-8") as fichier:
            ecriture = csv.writer(fichier)
            if args.bytetrack:
                ecriture.writerow(["image", "track_id", "x1", "y1", "x2", "y2", "tracker", "score_yolo"])
            else:
                ecriture.writerow(["image", "track_id", "x1", "y1", "x2", "y2"])
            for numero, chemin in enumerate(images, start=args.debut):
                with Image.open(chemin) as image:
                    originale = image.convert("RGB")
                if originale.size != dimensions:
                    raise ValueError(f"Dimensions différentes de seqinfo.ini : {chemin}")

                detections = modele.predict(
                    source=originale, classes=personnes, conf=confiance_yolo,
                    imgsz=args.taille, device=args.appareil, verbose=False,
                )[0].boxes.cpu().numpy()
                detections_sort = detections
                if args.bytetrack:
                    detections_sort = detections[detections.conf > args.confiance]
                boites = detections_sort.xyxy
                if args.bytetrack:
                    pistes_byte = byte.update(detections)
                    pistes_byte_fort = byte_fort.update(
                        detections[detections.conf >= regles["track_high_thresh"]]
                    )
                    panneau_byte = originale.copy()
                # Un pas par image consécutive, y compris sans détection.
                pistes = tracker.step(boites)

                dessin = ImageDraw.Draw(originale)
                for piste in pistes:
                    boite = piste.box()
                    ligne = [numero, piste.id, *boite]
                    if args.bytetrack:
                        ligne.extend(["SORT", ""])
                    ecriture.writerow(ligne)
                    tracer_boite(dessin, dimensions, boite, f"SORT ID {piste.id}", "cyan", police)
                dessin.text(
                    (12, 12), f"Image {numero:06d} | YOLO {len(boites)} | SORT {len(pistes)}",
                    font=police, fill="white", stroke_width=2, stroke_fill="black",
                )
                cadre = np.asarray(originale)
                if args.bytetrack:
                    dessin_byte = ImageDraw.Draw(panneau_byte)
                    dessin_byte.text(
                        (12, 12), f"Image {numero:06d} | ByteTrack | {len(pistes_byte)} pistes",
                        font=police, fill="white", stroke_width=2, stroke_fill="black",
                    )
                    for nom_tracker, trajectoires in (
                        ("ByteTrack", pistes_byte), ("ByteTrack_sans_faibles", pistes_byte_fort),
                    ):
                        for x1, y1, x2, y2, ident, score, _, _ in trajectoires:
                            boite = (x1, y1, x2, y2)
                            ecriture.writerow([numero, int(ident), *boite, nom_tracker, score])
                            if nom_tracker == "ByteTrack":
                                tracer_boite(
                                    dessin_byte, dimensions, boite, f"ID {int(ident)} | {score:.2f}",
                                    "orange", police,
                                )
                    cadre = np.concatenate((cadre, np.asarray(panneau_byte)), axis=1)
                video.write(cv2.cvtColor(cadre, cv2.COLOR_RGB2BGR))
                if numero == fin or (numero - args.debut + 1) % 10 == 0:
                    print(f"Image {numero}/{fin}", flush=True)
    finally:
        video.release()

    print(f"Vidéo : {chemin_video}")
    print(f"CSV : {chemin_csv}")


if __name__ == "__main__":
    main()
