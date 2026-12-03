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
