# Decisions pour la future evaluation

- Source officielle : https://motchallenge.net/data/MOT17/
- Evaluateur : https://github.com/JonathonLuiten/TrackEval
- SORT : https://arxiv.org/abs/1602.00763
- ByteTrack : https://github.com/ifzhang/ByteTrack

Nous commencerons par une sequence de la partie train, dont les annotations sont
disponibles. Le jeu test officiel ne fournit pas les memes references publiques.
La sequence exacte sera choisie a l'etape 3 selon l'acces et le volume des fichiers.

Les variantes DPM/FRCNN/SDP de MOT17 peuvent partager les memes images : ne pas
les compter comme trois scenes independantes. Ne pas mettre des copies de la
meme scene dans les ensembles de reglage et d'evaluation.

Reglage et evaluation finale utiliseront des scenes ou partitions disjointes,
definies avant les experiences. Un resultat sur un sous-ensemble sera annonce
comme tel, jamais comme un score global du benchmark MOT17.

Les references servent a evaluer, pas a fabriquer les detections YOLO. Les deux
suiveurs recoivent la meme source de detections, avec les faibles scores conserves
pour ByteTrack et les seuils de chaque methode documentes. Un protocole utilisant
les detections publiques MOT17 serait une experience distincte, a nommer clairement.

Les exports MOT et les annotations n'ont pas necessairement les memes colonnes.
On verifiera la convention 1-based des frames/coordonnees, largeur-hauteur versus
x2-y2, les classes et regions ignorees via le pretraitement officiel TrackEval.
Ne pas filtrer manuellement gt.txt sans protocole valide.

Les variations d'IDs, fausses detections et personnes entrant/sortant empechent
d'utiliser le simple nombre d'IDs comme mesure de changements d'identite.


## Première évaluation sur scènes complètes

L'extrait de MOT17-09 sert au diagnostic visuel. Les scènes 02 et 10,
choisies avant le calcul pour leur durée parmi les scènes encore inutilisées,
servent à cette comparaison (600 et 654 images). Chaque scène apparaît une
seule fois, sous le suffixe FRCNN du dossier. Les détections proviennent
de YOLO11n, taille 1280, classe personne. Le fichier public `det/det.txt`
ne participe pas à cette expérience.

- SORT maison utilise les détections de confiance supérieure à 0,25.
  Son seuil d'IoU vaut 0,20, avec `max_age=10` et `min_hits=3`.
- ByteTrack utilise la configuration Ultralytics épinglée par
  `requirements-yolo.txt`, avec un seuil fort de 0,25, un seuil faible
  de 0,10 et un tampon de 30 images.
- TrackEval lit les annotations après l'export, avec le prétraitement MOT17
  activé. Les exports contiennent les coins supérieurs gauches en base 1 et
  les largeurs et hauteurs en pixels. Les IDs redémarrent par scène.

Depuis `projet_mot`, avec l'environnement du projet (adapter le chemin du
Python si cet environnement est ailleurs) :

```powershell
.\.venv312\Scripts\python.exe -m pip install -r requirements-base.txt -r requirements-yolo.txt
git clone https://github.com/JonathonLuiten/TrackEval.git outputs/TrackEval
git -C outputs/TrackEval checkout 12c8791b303e0a0b50f753af204249e622d0281a
.\.venv312\Scripts\python.exe evaluer_mot17.py --train "C:\chemin\vers\MOT17\train" --trackeval outputs/TrackEval
```

Les exports et les résultats TrackEval se trouvent dans
`outputs/evaluation_mot17/`. Dans chaque dossier de résultats,
`pedestrian_detailed.csv` donne les valeurs par scène et la ligne combinée.
HOTA, IDF1 et MOTA sont présentés en pourcentage dans le résumé TrackEval.
IDSW est un nombre de changements d'identité au sens de la métrique CLEAR.
Le résultat combiné décrit uniquement les deux scènes de train retenues.

Pour recalculer les scores à partir d’exports complets déjà présents, ajoutez
`--reutiliser-exports`. Le script rend les anciens alias `np.float` et
`np.int` disponibles pendant l’appel à cette version de TrackEval pour la
compatibilité avec NumPy récent. Le clone de TrackEval conserve son code
d’origine.


## Sensibilité des paramètres SORT

MOT17-09-FRCNN sert au réglage. Les scènes 02 et 10 restent réservées
à la vérification du réglage retenu. On garde `min_hits=3`, les mêmes
poids YOLO et le seuil de confiance SORT à 0,25. Chaque image passe une
seule fois dans YOLO et les cinq suiveurs reçoivent les mêmes boîtes.

L’IoU est l’aire de l’intersection divisée par l’aire de l’union des
deux boîtes. SORT écarte les paires sous le seuil avant l’association.
On teste 0,10, 0,20 et 0,30 avec `max_age=10`, puis on teste 5 et
20 images avec le seuil à 0,20. Le réglage de référence (0,20 et 10)
est partagé entre les deux comparaisons. Comparer d’abord le HOTA,
puis lire IDF1, MOTA et IDSW pour décrire le compromis.

```powershell
.\.venv312\Scripts\python.exe mesurer_sensibilite_sort.py --train "C:\chemin\vers\MOT17\train" --trackeval outputs/TrackEval
```

TrackEval applique le même prétraitement MOT17 que dans la comparaison
avec ByteTrack. Le tableau se trouve dans
`outputs/sensibilite_sort/comparatif.csv`, avec les exports MOT et
les résultats détaillés dans des sous-dossiers.


## Vérification du seuil IoU sur les scènes 02 et 10

Le seuil de 0,30 a été retenu sur MOT17-09 selon le HOTA. L’option
`--verification` compare ce seuil à la référence de 0,20 avec
`max_age=10` et `min_hits=3`. Les identifiants redémarrent à chaque
scène, et une seule inférence YOLO par image fournit les détections
aux deux configurations.

```powershell
.\.venv312\Scripts\python.exe mesurer_sensibilite_sort.py --train "C:\chemin\vers\MOT17\train" --trackeval outputs/TrackEval --verification
```

Le tableau `outputs/verification_sort/comparatif.csv` contient les
scores par scène et le résultat combiné TrackEval. Le résultat combiné
utilise les associations et compteurs agrégés par TrackEval.
