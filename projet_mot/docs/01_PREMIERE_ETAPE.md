# Etape 1 — comprendre les entrees et les identifiants

Aujourd'hui, executer les tests puis demo_synthetique.py. Ne pas telecharger
MOT17 et ne pas modifier les matrices avant de comprendre ce premier exemple.

1. Une detection est une boite [x1, y1, x2, y2] pour une image.
2. Une piste est une hypothese sur le meme objet au fil des images.
3. L'identifiant est attribue par le suiveur ; il n'est pas une reconnaissance de personne.
4. A chaque image, Kalman predit les boites. L'IoU mesure leur recouvrement avec
   les nouvelles detections. L'affectation associe les boites compatibles.
5. Une mesure associee corrige l'estimation. Une detection restante cree une piste.
6. Une piste perdue reste en memoire un nombre limite d'images.

## Lire la demonstration

- A et B sont des noms de reference pour verifier l'exemple ; le suiveur ne les recoit pas.
- Les deux objets sont separes et se deplacent regulierement, sans croisement.
- min_hits=2 : aucune piste n'est encore affichee a la premiere image.
- A n'est pas detecte aux images 8 et 9 : sa prediction reste en memoire,
  mais sa boite n'est pas exportee durant cette absence.
- A reapparait a l'image 10 et doit reprendre son ID.
- max_age=3 est un nombre d'images, pas une duree en secondes.
- Le programme remplace le CSV de demonstration a chaque execution.

## Questions a expliquer avec vos mots

1. Pourquoi voit-on des detections sans identifiant a la premiere image ?
2. Comment le programme garde-t-il une piste sans nouvelle mesure ?
3. Pourquoi changer l'ordre des detections ne doit-il pas changer leurs IDs ?
4. Quelle difference entre une piste perdue et une piste supprimee ?
5. Pourquoi cet exemple ne suffit-il pas a conclure que le suivi est performant ?

## Ensuite, les mathematiques

On etudiera l'etat [cx, cy, aire, ratio, vx, vy, v_aire], puis F, H, P, Q et R,
la prediction, l'innovation, le gain K et la correction. Le code reutilise notre
Kalman NumPy. scipy.optimize.linear_sum_assignment resout l'affectation lineaire ;
sa variante interne ne doit pas etre presentee comme un code hongrois ecrit par nous.
