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

    modele = YOLO(args.modele)
    if modele.task != "detect":
        parser.error("Choisissez un modèle YOLO de détection.")
    personnes = [indice for indice, nom in modele.names.items() if nom.lower() == "person"]
    if not personnes:
        parser.error("Le modèle doit contenir une classe nommée person.")

    args.sortie.mkdir(parents=True, exist_ok=True)
    nom = f"sort_{args.sequence.resolve().name}_{args.debut:06d}_{fin:06d}"
    chemin_video = args.sortie / f"{nom}.mp4"
    chemin_csv = args.sortie / f"{nom}.csv"
    video = cv2.VideoWriter(
        str(chemin_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, dimensions,
    )
    if not video.isOpened():
        video.release()
        raise RuntimeError(f"Impossible d’ouvrir la vidéo de sortie : {chemin_video}")

    police = ImageFont.load_default(size=20)
    try:
        with chemin_csv.open("w", newline="", encoding="utf-8") as fichier:
            ecriture = csv.writer(fichier)
            ecriture.writerow(["image", "track_id", "x1", "y1", "x2", "y2"])
            for numero, chemin in enumerate(images, start=args.debut):
                with Image.open(chemin) as image:
                    originale = image.convert("RGB")
                if originale.size != dimensions:
                    raise ValueError(f"Dimensions différentes de seqinfo.ini : {chemin}")

                resultat = modele.predict(
                    source=originale, classes=personnes, conf=args.confiance,
                    imgsz=args.taille, device=args.appareil, verbose=False,
                )[0]
                boites = resultat.boxes.xyxy.cpu().numpy()
                # Un pas par image consécutive, y compris sans détection.
                pistes = tracker.step(boites)

                dessin = ImageDraw.Draw(originale)
                for piste in pistes:
                    boite = piste.box()
                    ecriture.writerow([numero, piste.id, *boite])
                    tracer_boite(dessin, dimensions, boite, f"SORT ID {piste.id}", "cyan", police)
                dessin.text(
                    (12, 12), f"Image {numero:06d} | YOLO {len(boites)} | SORT {len(pistes)}",
                    font=police, fill="white", stroke_width=2, stroke_fill="black",
                )
                video.write(cv2.cvtColor(np.asarray(originale), cv2.COLOR_RGB2BGR))
                if numero == fin or (numero - args.debut + 1) % 10 == 0:
                    print(f"Image {numero}/{fin}", flush=True)
    finally:
        video.release()

    print(f"Vidéo : {chemin_video}")
    print(f"CSV : {chemin_csv}")


if __name__ == "__main__":
    main()
