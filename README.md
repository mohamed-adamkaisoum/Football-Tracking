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
