# Rapport clinique du modèle infections : témoin DINOv2, avec peaux I à III

665 patients de phototype IV à VI ou Monk 6 et plus, dont 193 avec une infection. Validation croisée par patient en 5 découpages : chacun est testé une fois, par un modèle qui ne l'a jamais vu.

**Distinguer infection et non infection :** AUROC moyenne 0.71 (0.65 à 0.77), de 0.64 à 0.76 selon le découpage. Le hasard donne 0,50.

## Deux réglages

Moyenne des découpages, avec l'intervalle de confiance à 95 %. Les seuils sont choisis sur la validation.

| Réglage | Sensibilité (infections trouvées) | Spécificité (non-infections laissées tranquilles) | Quand il alerte, il a raison |
|---|---|---|---|
| Alerter dès « incertain » | 90 % (84 à 96) | 26 % (17 à 36) | 174/523, soit 33 % (29 à 37) |
| Alerter si « probable » | 36 % (25 à 46) | 90 % (85 à 95) | 69/116, soit 59 % (50 à 68) |

## Ce que veut dire chaque réponse

| Réponse | Patients | Vraie infection |
|---|---|---|
| probable | 116 | 69/116, soit 59 % (50 à 68) |
| incertain | 407 | 105/407, soit 26 % (22 à 30) |
| peu probable | 142 | 19/142, soit 13 % (9 à 20) |

## Les probabilités sont-elles justes ?

Écart moyen entre probabilité annoncée et fréquence réelle : 4 points.

| Patients | Probabilité annoncée | Infections réelles |
|---|---|---|
| 133 | 10 % | 14 % |
| 133 | 19 % | 20 % |
| 133 | 26 % | 25 % |
| 133 | 36 % | 28 % |
| 133 | 52 % | 59 % |

Ces probabilités valent pour un groupe où 29 % des patients ont une infection. Ailleurs, il faut les recalibrer.

## Selon la fréquence des infections dans la consultation

Calcul à partir des mesures ci-dessus, en alertant dès « incertain ».

| Patients infectés | Une alerte est juste | L'absence d'alerte est juste |
|---|---|---|
| 10 % | 12 % | 96 % |
| 30 % | 34 % | 86 % |
| 50 % | 55 % | 73 % |

## Par phototype, en alertant dès « incertain »

| Phototype | Infections trouvées | Fausses alertes |
|---|---|---|
| IV | 104/114, soit 91 % (85 à 95) | 227/288, soit 79 % (74 à 83) |
| V | 59/67, soit 88 % (78 à 94) | 92/146, soit 63 % (55 à 70) |
| VI | 4/5, soit 80 % (38 à 96) | 16/22, soit 73 % (52 à 87) |

## Par maladie : le modèle donne-t-il le bon nom ?

| Maladie | Bien nommée | Spécificité | F1 |
|---|---|---|---|
| non infectieux | 380/472, soit 81 % (77 à 84) | 47 % | 0.80 |
| dermatophytose | 7/26, soit 27 % (14 à 46) | 96 % | 0.25 |
| impetigo | 1/23, soit 4 % (1 à 21) | 98 % | 0.05 |
| folliculite | 15/41, soit 37 % (24 à 52) | 96 % | 0.37 |
| herpes | 4/22, soit 18 % (7 à 39) | 98 % | 0.21 |
| zona | 5/13, soit 38 % (18 à 64) | 97 % | 0.25 |
| molluscum | 2/10, soit 20 % (6 à 51) | 99 % | 0.25 |
| autre infection | 11/58, soit 19 % (11 à 31) | 94 % | 0.21 |

## Ce que ce rapport ne prouve pas

- La référence est l'avis de dermatologues sur photo, sans prélèvement ni examen.
- Aucun médecin n'a été comparé au modèle sur les mêmes photos.
- Les photos ont été envoyées par des volontaires aux États-Unis, pas en Afrique.
- Les cas où une infection est citée sans arriver en tête sont exclus. La vraie vie est plus difficile.
- Les découpages partagent des patients d'apprentissage : l'intervalle de confiance est un peu trop étroit.

**Prototype de recherche : ne pas utiliser pour un patient.**
