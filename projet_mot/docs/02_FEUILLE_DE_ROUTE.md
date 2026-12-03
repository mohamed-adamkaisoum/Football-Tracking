# Parcours individuel vers la presentation

| Etape | Production | Validation |
|---|---|---|
| 1. Base synthetique | Code reutilise, tests, demo | Expliquer detection, piste, ID et disparition |
| 2. Kalman et association | Exemple numerique et equations | Relier chaque matrice au code |
| 3. Donnees MOT17 | Inspection d'une sequence train et formats | Distinguer images, detections et verite terrain |
| 4. Detection et SORT | Inference YOLO mise en cache et export MOT | Meme boite, bonnes coordonnees et bons numeros d'images |
| 5. ByteTrack | Adaptateur et sorties compatibles | Memes detections source, seuils documentes |
| 6. Evaluation | TrackEval : MOTA, IDF1, HOTA, IDSW | References correctes et pretraitement officiel |
| 7. Experiences | IoU, max_age, occultations, croisements | Parametres fixes, tableaux et cas d'echec |
| 8. Restitution | Rapport 8 pages, slides et videos | Refaire la demo et expliquer sans lire |

Apres chaque etape : tests adaptes, note de verification, commit et publication
sur GitHub. Aucune mesure ne sera annoncee sans resultat reproductible.
Le collegue recevra ensuite les guides ; aucune partie ne depend de son travail.

## Statut de cette livraison

Seule l'etape 1 est preparee. ByteTrack, TrackEval et MOT17 ne sont pas encore
integres dans ce nouveau dossier. Le prototype football reste accessible a la
racine du depot et dans l'historique. Les extensions restent reportees.
