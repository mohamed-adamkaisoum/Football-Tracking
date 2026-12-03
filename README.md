# Projet universitaire : suivi multi-objets

**Nouveau point de depart : [projet_mot](projet_mot/README.md).**

Le travail se fait maintenant individuellement, avec priorite a MOT17, SORT maison,
ByteTrack, TrackEval et aux mathematiques. Le prototype football ci-dessous est
conserve pour la tracabilite et les extensions futures.

---

# Football Tracking — projet Computer Vision

Sujet 26 : suivi multi-objets, detection, filtre de Kalman et association.
Objectif prioritaire : implementation pedagogique, comparaison a ByteTrack,
evaluation, mathematiques, rapport et presentation.

## Installation Windows

Python 3.12 64 bits, puis `install_windows.bat`. Les anciens paquets figes issus
du prototype Linux ne sont pas repris : ils ont pose des difficultes sous Windows.
Les dependances ne sont pas verrouillees ; enregistrer l'environnement local avec
`.venv312\Scripts\python.exe -m pip freeze > environnement_local.txt`.
Ne pas versionner les chemins locaux ou informations sensibles de ce fichier sans revue.

## Detection

```powershell
.\.venv312\Scripts\python.exe download_video.py 08fd33_0
.\.venv312\Scripts\python.exe detect.py data\08fd33_0.mp4 --seconds 5
```

La video originale et les poids se telechargent separement. Les personnes detectees
incluent joueurs, arbitres et personnel. Pas de reconnaissance des noms.
Sources : [notebook Roboflow](https://github.com/roboflow/notebooks/blob/main/notebooks/how-to-track-football-players.ipynb)
et [DFL Bundesliga Data Shootout](https://www.kaggle.com/competitions/dfl-bundesliga-data-shootout).
Respecter les conditions des sources et des dependances. Aucune licence globale
n'est attribuee aux contenus tiers par ce depot.

## Tracabilite

Les etapes historiques sont reprises par des commits crees a la date de leur import,
sans antidater l'historique. Chaque nouvelle version doit etre verifiee puis committee
et poussee sur GitHub. Les videos, modeles et donnees ne sont pas inclus dans Git.

## Suivi SORT maison

```powershell
.\.venv312\Scripts\python.exe track_video.py data\08fd33_0.mp4 --detections outputs\detection.csv --seconds 5
.\.venv312\Scripts\python.exe -m unittest discover -s . -p test_sort_maison.py
```

Implementation independante de type SORT : etat a 7 composantes, Kalman,
IoU, affectation lineaire et cycle de pistes. Les IDs ne sont pas les noms des joueurs.
Documentation mathematique dans `docs/MATHEMATIQUES.txt`.
Reference : Bewley et al., [SORT](https://arxiv.org/abs/1602.00763), ICIP 2016.

## Etape en cours : comparaison a ByteTrack

L'utilisateur a genere sur son PC un nouveau CSV avec `--conf 0.1` :

```powershell
.\.venv312\Scripts\python.exe detect.py data\08fd33_0.mp4 --seconds 5 --conf 0.1 --output outputs\detection_conf01.mp4
```

Ce CSV local n'a pas ete recu ici. Le comparateur ByteTrack reste a implementer.
SORT fonctionne mais des pistes se fragmentent, surtout pour les joueurs eloignes.
HOTA/IDF1 non encore mesures : des annotations de reference sont necessaires.

## Suite du travail

1. Comparateur SORT/ByteTrack avec entrees et parametres documentes.
2. Evaluation annotee, etude des seuils et occultations.
3. Rapport et presentation avec mathematiques.
4. Si le temps le permet : couleurs des equipes, ballon, identites/actions.
