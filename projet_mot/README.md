# Suivi multi-objets — parcours universitaire

Travail realise individuellement par Mohamed Adam Kaisoum. Le collegue pourra
ensuite etre accompagne a partir des guides et des experiences reproductibles.

## Objectif du module

Construire un suiveur de type SORT (detecteur, Kalman et association), le comparer
a ByteTrack, mesurer MOTA, IDF1, HOTA et les changements d'identite, analyser
l'IoU, max_age et les occultations, puis produire les videos et le rapport de 8 pages.

## Ce que cette version fait

- Reutilise le Kalman et l'association ecrits dans le prototype football.
- Fournit une demonstration synthetique reproductible, sans video a telecharger.
- Teste mouvement, disparition courte et gestion des pistes.
- Prepare les dossiers MOT17 et les guides de progression.

Ce n'est pas encore un pipeline MOT17, un comparateur ByteTrack ou une evaluation.
Aucun score MOTA, IDF1 ou HOTA n'est annonce a ce stade.

## Premiere execution sous Windows

Ouvrir CE dossier `projet_mot` dans VS Code. Python 3.12 64 bits recommande.
Si votre ancien environnement fonctionne, vous pouvez utiliser son python.exe
directement pour eviter une nouvelle installation. Sinon :

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements-base.txt
.\.venv312\Scripts\python.exe -m unittest discover -s tests -v
.\.venv312\Scripts\python.exe demo_synthetique.py
```

La premiere etape ne demande que NumPy et SciPy, pas YOLO, CUDA ou FilterPy.
Le Kalman est implemente avec NumPy ; les outils supplementaires seront ajoutes
au moment ou ils servent. Le fichier requirements-base.txt fixe des plages de
compatibilite, pas un environnement entierement verrouille.

## Aperçu YOLO sur une image MOT17

Depuis le dossier `projet_mot` du dépôt, utilisez le Python de votre
environnement virtuel. Exemple avec `.venv312` dans ce même dossier :

```powershell
.\.venv312\Scripts\python.exe -m pip install -r requirements-yolo.txt
.\.venv312\Scripts\python.exe comparer_yolo_mot17.py --sequence "C:\chemin\vers\MOT17-09-FRCNN" --image 1
```

Au premier lancement, Ultralytics télécharge les poids préentraînés
`yolo11n.pt`. Le script utilise le CPU par défaut. Les options `--modele`,
`--confiance`, `--taille` et `--appareil` permettent d'adapter l'inférence.
L'option `--sans-affichage` conserve la sauvegarde sans ouvrir de fenêtre.

Le PNG dans `outputs/` affiche à gauche les piétons actifs de référence
(`GT ID` correspond à la deuxième colonne du fichier GT) et à droite les
détections de personnes avec leur confiance YOLO. Le détecteur reçoit
uniquement l'image originale. Le CSV contient une ligne par prédiction,
avec sa classe, son score et ses coins `x1,y1,x2,y2` en pixels de l'image
originale, d'origine zéro. Le numéro d'image suit la numérotation MOT17.

MOT17 donne le coin supérieur gauche en base 1 et les dimensions en pixels.
Le script retire 1 à gauche et en haut, puis ajoute la largeur et la hauteur
pour obtenir les bornes de droite et du bas. Pour le dessin, Pillow demande
des pixels de fin inclusifs. Le rendu arrondit la borne de fin vers le haut
puis retire 1. Le CSV conserve les coordonnées flottantes fournies par YOLO.
Voir la [description du format MOTChallenge](https://link.springer.com/article/10.1007/s11263-020-01393-0).

Cet aperçu visuel se limite à une image. Les classes et régions ignorées de
MOT17 nécessitent le protocole officiel avant de calculer des faux positifs
ou des métriques.

## Suivi YOLO → SORT sur un extrait MOT17

Depuis le même dossier et avec le même environnement que pour l’aperçu :

```powershell
.\.venv312\Scripts\python.exe suivre_sort_mot17.py --sequence "C:\chemin\vers\MOT17-09-FRCNN" --debut 1 --nombre 60
```

Le script lit les images consécutives et la cadence de `seqinfo.ini`. Pour
chaque image, YOLO détecte les personnes, puis SORT reçoit leurs boîtes
`xyxy` en pixels d’origine zéro. Les seules entrées sont les images et les
métadonnées. Le seuil YOLO se règle avec `--confiance`. SORT prédit les boîtes
avec le filtre de Kalman et associe les détections via l’IoU et l’algorithme
hongrois. `--iou` règle le seuil d’association, `--max-age` le nombre
d’images manquées tolérées et `--min-hits` les détections consécutives
nécessaires pour confirmer une piste.

Dans `outputs/`, la vidéo affiche les ID SORT et le CSV donne une ligne par
piste confirmée et observée, avec sa boîte estimée par SORT. Les identifiants
sont propres à cette exécution. Un trou dans le CSV peut correspondre à une
piste encore en mémoire. L’extrait sert à examiner visuellement le suivi
avant l’évaluation officielle.

## Comparaison visuelle avec ByteTrack

Ajoutez `--bytetrack` à la commande précédente. Un seul appel YOLO par
image fournit les boîtes aux deux trackers. SORT garde son seuil de 0,25
par défaut. ByteTrack utilise les seuils du fichier `bytetrack.yaml`
d’Ultralytics : détections fortes à partir de 0,25 et détections faibles
au-dessus de 0,10 et sous 0,25. Le CSV inclut aussi un passage témoin
`ByteTrack_sans_faibles`, avec les mêmes réglages de suivi et uniquement
les détections fortes. Cela permet d’isoler l’effet des boîtes faibles.

La vidéo met SORT à gauche et ByteTrack à droite. Le score à côté d’un
ID ByteTrack est la confiance YOLO de la détection associée. Les ID
appartiennent à chaque tracker. La vidéo et le CSV de la comparaison
ont leur propre nom dans `outputs/`.

## Dossiers

| Element | Role |
|---|---|
| sort_maison.py | Etat, matrices de Kalman, IoU, association et pistes |
| demo_synthetique.py | Exemple de deux objets et d'une detection manquante |
| tests/ | Tests de comportement recuperes du prototype |
| docs/01_PREMIERE_ETAPE.md | Ce qu'il faut comprendre maintenant |
| docs/02_FEUILLE_DE_ROUTE.md | Etapes suivantes et criteres de validation |
| docs/03_PROTOCOLE_MOT17.md | Regles pour la future evaluation |
| data/MOT17/ | Donnees originales, a ajouter plus tard |
| outputs/ | Resultats generes, exclus de Git |
| experiments/ | Parametres et comptes rendus a versionner |

## Priorites

Le football, les couleurs d'equipes, le ballon et les actions sont reportes.
Une etape est terminee quand le programme fonctionne ET que vous pouvez
expliquer ses entrees, son calcul, ses sorties et ses limites.

Voir `docs/01_PREMIERE_ETAPE.md` en premier.
