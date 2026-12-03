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
