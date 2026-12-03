"""Compare visuellement les annotations MOT17 et YOLO sur une image."""

import argparse
from configparser import ConfigParser
import csv
from math import ceil, floor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def annotations_pietons(chemin, numero):
    with chemin.open(newline="", encoding="utf-8") as fichier:
        for ligne in csv.reader(fichier):
            if not ligne or int(ligne[0]) != numero:
                continue
            if int(ligne[6]) != 1 or int(ligne[7]) != 1:
                continue
            x, y, largeur, hauteur = map(float, ligne[2:6])
            gauche, haut = x - 1, y - 1
            yield int(ligne[1]), (gauche, haut, gauche + largeur, haut + hauteur)


def tracer_boite(dessin, dimensions, boite, libelle, couleur, police):
    largeur, hauteur = dimensions
    x1, y1, x2, y2 = boite
    # La boîte continue a une borne haute exclue. Pillow inclut les deux pixels.
    gauche, haut = max(0, floor(x1)), max(0, floor(y1))
    droite, bas = min(largeur, ceil(x2)) - 1, min(hauteur, ceil(y2)) - 1
    if gauche > droite or haut > bas:
        return
    dessin.rectangle((gauche, haut, droite, bas), outline=couleur, width=3)
    largeur_texte = ceil(dessin.textlength(libelle, font=police))
    x_texte = min(gauche, max(0, largeur - largeur_texte - 2))
    dessin.text(
        (x_texte, max(0, haut - 22)), libelle, font=police,
        fill=couleur, stroke_width=2, stroke_fill="black",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", type=Path, required=True, help="Dossier MOT17")
    parser.add_argument("--image", type=int, default=1, help="Numéro MOT17, à partir de 1")
    parser.add_argument("--modele", default="yolo11n.pt", help="Poids YOLO de détection")
    parser.add_argument("--confiance", type=float, default=0.25)
    parser.add_argument("--taille", type=int, default=1280, help="Taille d’inférence")
    parser.add_argument("--appareil", default="cpu", help="cpu ou numéro de GPU")
    parser.add_argument("--sortie", type=Path, default=Path(__file__).parent / "outputs")
    parser.add_argument("--sans-affichage", action="store_true")
    args = parser.parse_args()
    if not 0 < args.confiance <= 1 or args.taille <= 0:
        parser.error("La confiance doit être dans ]0, 1] et la taille doit être positive.")

    config = ConfigParser()
    if not config.read(args.sequence / "seqinfo.ini", encoding="utf-8-sig"):
        parser.error("seqinfo.ini est introuvable dans le dossier de la séquence.")
    sequence = config["Sequence"]
    if not 1 <= args.image <= sequence.getint("seqLength"):
        parser.error("Le numéro d’image est hors de la séquence.")
    nom_image = f"{args.image:06d}{sequence['imExt']}"
    chemin_image = args.sequence / sequence["imDir"] / nom_image
    chemin_gt = args.sequence / "gt" / "gt.txt"
    for chemin in (chemin_image, chemin_gt):
        if not chemin.is_file():
            parser.error(f"Fichier introuvable : {chemin}")

    from ultralytics import YOLO

    modele = YOLO(args.modele)
    if modele.task != "detect":
        parser.error("Choisissez un modèle YOLO de détection.")
    personnes = [indice for indice, nom in modele.names.items() if nom.lower() == "person"]
    if not personnes:
        parser.error("Le modèle doit contenir une classe nommée person.")

    with Image.open(chemin_image) as image:
        originale = image.convert("RGB")

    # Le détecteur reçoit uniquement les pixels de l’image originale.
    resultat = modele.predict(
        source=originale, classes=personnes, conf=args.confiance,
        imgsz=args.taille, device=args.appareil, verbose=False,
    )[0]
    boites = resultat.boxes.xyxy.cpu().tolist()
    scores = resultat.boxes.conf.cpu().tolist()
    classes = [int(indice) for indice in resultat.boxes.cls.cpu().tolist()]
    annotations = list(annotations_pietons(chemin_gt, args.image))

    gauche, droite = originale.copy(), originale.copy()
    dessin_gt, dessin_yolo = ImageDraw.Draw(gauche), ImageDraw.Draw(droite)
    police = ImageFont.load_default(size=20)
    for identifiant, boite in annotations:
        tracer_boite(dessin_gt, originale.size, boite, f"GT ID {identifiant}", "lime", police)
    for boite, score in zip(boites, scores):
        tracer_boite(dessin_yolo, originale.size, boite, f"YOLO {score:.2f}", "cyan", police)

    largeur, hauteur = originale.size
    comparaison = Image.new("RGB", (2 * largeur, hauteur + 40), "#171717")
    comparaison.paste(gauche, (0, 40))
    comparaison.paste(droite, (largeur, 40))
    titre = ImageDraw.Draw(comparaison)
    titre.text((12, 9), "Référence MOT17 — piétons actifs", font=police, fill="white")
    titre.text((largeur + 12, 9), "YOLO — personnes détectées", font=police, fill="white")

    args.sortie.mkdir(parents=True, exist_ok=True)
    suffixe = f"{args.sequence.resolve().name}_{args.image:06d}"
    chemin_comparaison = args.sortie / f"comparaison_{suffixe}.png"
    chemin_csv = args.sortie / f"yolo_{suffixe}.csv"
    comparaison.save(chemin_comparaison)
    with chemin_csv.open("w", newline="", encoding="utf-8") as fichier:
        ecriture = csv.writer(fichier)
        ecriture.writerow(["image", "classe_id", "classe", "x1", "y1", "x2", "y2", "confiance"])
        for boite, score, classe in zip(boites, scores, classes):
            ecriture.writerow([args.image, classe, modele.names[classe], *boite, score])

    print(f"{len(annotations)} annotations GT et {len(boites)} prédictions YOLO affichées.")
    print(f"Comparaison : {chemin_comparaison}")
    print(f"CSV : {chemin_csv}")
    if not args.sans_affichage:
        comparaison.show()


if __name__ == "__main__":
    main()
