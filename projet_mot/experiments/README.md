# Journal d’expériences

## SORT et ByteTrack sur deux scènes de train MOT17

Le protocole et la commande de reproduction figurent dans le
[guide MOT17](../docs/03_PROTOCOLE_MOT17.md). L’expérience couvre les
1 254 images des scènes 02 et 10. Elle utilise YOLO11n sur CPU, avec
Ultralytics 8.4.226, Python 3.12.10, PyTorch 2.15.0+cpu, NumPy 2.5.5,
SciPy 1.18.1 et LAP 0.5.14. SHA-256 des poids utilisés :

```text
0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1
```

| Scène | Suiveur | HOTA (%) | IDF1 (%) | MOTA (%) | IDSW |
|---|---|---:|---:|---:|---:|
| 02 | SORT | 30,55 | 37,90 | 30,00 | 127 |
| 02 | ByteTrack | 32,35 | 38,86 | 29,76 | 112 |
| 10 | SORT | 34,32 | 42,73 | 49,23 | 154 |
| 10 | ByteTrack | 35,84 | 44,26 | 48,59 | 203 |
| Combiné TrackEval | SORT | 32,22 | 40,04 | 37,86 | 281 |
| Combiné TrackEval | ByteTrack | 33,89 | 41,20 | 37,45 | 315 |

ByteTrack obtient un HOTA et un IDF1 plus élevés sur les deux scènes.
L’effet sur les changements d’identité dépend de la scène : 15 de moins
sur la 02, 49 de plus sur la 10. Le résultat combiné a 250 omissions
en moins, 343 faux positifs en plus et 34 changements d’identité en plus.
Avec MOTA = 1 − (FN + FP + IDSW) / GT et 31 420 observations de référence,
cela explique la baisse de 0,40 point pour ByteTrack. Les deux configurations
diffèrent aussi par les règles d’association et la durée de conservation des
pistes. Ces résultats décrivent les deux scènes retenues dans le jeu train.


## Sensibilité de SORT sur MOT17-09-FRCNN

Les cinq essais utilisent les 525 images et les mêmes détections YOLO.
Le [protocole](../docs/03_PROTOCOLE_MOT17.md) décrit la reproduction.
Le réglage (0,20 et 10) reproduit les 414 observations du premier extrait.

| Seuil IoU | max_age (images) | HOTA (%) | IDF1 (%) | MOTA (%) | IDSW |
|---|---:|---:|---:|---:|---:|
| 0,10 | 10 | 42,12 | 49,86 | 61,13 | 65 |
| 0,20 | 10 | 43,76 | 53,15 | 61,43 | 61 |
| 0,30 | 10 | 45,36 | 55,54 | 61,75 | 60 |
| 0,20 | 5 | 43,48 | 52,69 | 61,62 | 59 |
| 0,20 | 20 | 42,67 | 52,50 | 61,07 | 75 |

Avec un seuil d’IoU de 0,30, le score d’association AssA passe de 36,12
à 38,79 et le score de détection DetA reste proche (53,31 à 53,36).
Le gain de HOTA s’accompagne de 22 faux positifs en moins et de 6
omissions en plus. Ce réglage est le candidat à vérifier sur les
scènes 02 et 10, car il obtient le meilleur HOTA de la grille.

À IoU 0,20, passer de 10 à 20 images de mémoire réduit les omissions
de 13, mais ajoute 18 faux positifs et 14 changements d’identité.
Avec 5 images, SORT obtient le plus petit nombre de changements
d’identité de la grille et un HOTA légèrement inférieur à la référence.
Ces observations sont propres à la scène de réglage et les deux
paramètres ont été étudiés séparément.


## Vérification de l’IoU à 0,30 sur MOT17-02 et MOT17-10

Le candidat retenu sur la scène 09 a été comparé à l’IoU 0,20
sur 1 254 images avec `max_age=10` et `min_hits=3`. Les deux
configurations partagent les détections YOLO et le prétraitement TrackEval.
Les deux exports du réglage initial sont identiques aux exports précédents.

| Scène | Seuil IoU | HOTA (%) | IDF1 (%) | MOTA (%) | IDSW |
|---|---:|---:|---:|---:|---:|
| 02 | 0,20 | 30,55 | 37,90 | 30,00 | 127 |
| 02 | 0,30 | 31,12 | 38,51 | 30,12 | 125 |
| 10 | 0,20 | 34,32 | 42,73 | 49,23 | 154 |
| 10 | 0,30 | 34,86 | 43,38 | 48,56 | 178 |
| Combiné TrackEval | 0,20 | 32,22 | 40,04 | 37,86 | 281 |
| Combiné TrackEval | 0,30 | 32,77 | 40,66 | 37,65 | 303 |

À 0,30, le HOTA progresse sur les deux scènes et le score combiné
gagne 0,55 point. L’AssA combiné gagne 1,22 point, avec un DetA en
baisse de 0,21 point. Le filtre d’association plus strict réduit les
faux positifs de 61, mais ajoute 103 omissions et 22 changements
d’identité, ce qui explique la baisse du MOTA. La scène 10 concentre
la hausse des changements d’identité, avec 24 de plus contre 2 de
moins sur la scène 02.

Le seuil 0,30 a donc un intérêt si le HOTA est le critère prioritaire.
Sur ces scènes, le seuil 0,20 donne un meilleur MOTA combiné et moins
de changements d’identité. La taille de ce sous-ensemble limite la
portée de la conclusion.
