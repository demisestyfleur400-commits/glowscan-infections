# Analyses de l'article

665 cas à peau foncée, dont 193 infections. Référence : peaux foncées seules. Candidate : avec peaux claires à l'apprentissage.

## Mesures, moyenne des découpages

| Mesure | Référence | Candidate |
|---|---|---|
| auroc | 0.63 (0.57 à 0.68) | 0.73 (0.70 à 0.76) |
| sensibilite_bas | 0.90 (0.82 à 0.97) | 0.91 (0.86 à 0.95) |
| specificite_bas | 0.17 (0.09 à 0.25) | 0.27 (0.20 à 0.34) |
| sensibilite_haut | 0.21 (0.09 à 0.33) | 0.36 (0.31 à 0.41) |
| specificite_haut | 0.92 (0.87 à 0.96) | 0.90 (0.87 à 0.93) |

## Écart entre les versions

| Mesure | Méthode | Écart |
|---|---|---|
| auroc | bootstrap apparié | 0.103 (0.064 à 0.142) |
| spécificité à 80 % de sensibilité | bootstrap apparié | 0.261 (0.070 à 0.314) |
| spécificité à 90 % de sensibilité | bootstrap apparié | 0.100 (0.010 à 0.245) |
| auroc | Nadeau et Bengio | 0.103 (-0.001 à 0.206) |

## Réponses sur les mêmes cas

| Réponse | Référence | Candidate | p (McNemar exact) |
|---|---|---|---|
| Infections trouvées, seuil bas | 173/193 | 175/193 | 0.85 |
| Fausses alertes, seuil bas | 392/472 | 343/472 | < 0,001 |
| Infections trouvées, seuil haut | 41/193 | 70/193 | < 0,001 |
| Fausses alertes, seuil haut | 40/472 | 47/472 | 0.39 |
| Infections bien nommées | 20/193 | 55/193 | < 0,001 |
| Cas non infectieux bien classés | 387/472 | 333/472 | < 0,001 |

## Calibration de la version candidate

| Cas | Probabilité annoncée | Infections réelles |
|---|---|---|
| 133 | 11 % | 14 % |
| 133 | 19 % | 12 % |
| 133 | 25 % | 29 % |
| 133 | 34 % | 32 % |
| 133 | 55 % | 59 % |

## AUROC par groupe

| Groupe | Cas | Infections | Référence | Candidate |
|---|---|---|---|---|
| phototype IV | 402 | 114 | 0.64 (0.58 à 0.70) | 0.74 (0.68 à 0.79) |
| phototype V | 213 | 67 | 0.62 (0.54 à 0.69) | 0.74 (0.66 à 0.80) |
| phototype VI | 27 | 5 | trop peu de cas | trop peu de cas |
| femmes | 212 | 63 | 0.63 (0.54 à 0.71) | 0.74 (0.67 à 0.82) |
| hommes | 119 | 39 | 0.60 (0.48 à 0.73) | 0.71 (0.61 à 0.82) |
| sexe non précisé | 334 | 91 | 0.63 (0.56 à 0.70) | 0.73 (0.66 à 0.79) |

## Cas évalués

| Caractéristique | Cas |
|---|---|
| femmes | 212 |
| hommes | 119 |
| sexe non précisé | 334 |
| âge connu | 278 |
| moins de 40 ans | 174 |
| origine déclarée | 347 |
| noir ou afro-américain | 143 |

**Prototype de recherche : ne pas utiliser pour un patient.**
