# Rapport clinique du modèle infections : expérience avec peaux I à III

665 patients de phototype IV à VI ou Monk 6 et plus, dont 193 avec une infection. Validation croisée par patient en 5 découpages : chacun est testé une fois, par un modèle qui ne l'a jamais vu.

**Distinguer infection et non infection :** AUROC moyenne 0.73 (0.70 à 0.76), de 0.70 à 0.75 selon le découpage. Le hasard donne 0,50.

## Deux réglages

Moyenne des découpages, avec l'intervalle de confiance à 95 %. Les seuils sont choisis sur la validation.

| Réglage | Sensibilité (infections trouvées) | Spécificité (non-infections laissées tranquilles) | Quand il alerte, il a raison |
|---|---|---|---|
| Alerter dès « incertain » | 91 % (86 à 95) | 27 % (20 à 34) | 175/518, soit 34 % (30 à 38) |
| Alerter si « probable » | 36 % (31 à 41) | 90 % (87 à 93) | 70/117, soit 60 % (51 à 68) |

## Ce que veut dire chaque réponse

| Réponse | Patients | Vraie infection |
|---|---|---|
| probable | 117 | 70/117, soit 60 % (51 à 68) |
| incertain | 401 | 105/401, soit 26 % (22 à 31) |
| peu probable | 147 | 18/147, soit 12 % (8 à 19) |

## Les probabilités sont-elles justes ?

Écart moyen entre probabilité annoncée et fréquence réelle : 4 points.

| Patients | Probabilité annoncée | Infections réelles |
|---|---|---|
| 133 | 11 % | 14 % |
| 133 | 19 % | 12 % |
| 133 | 25 % | 29 % |
| 133 | 34 % | 32 % |
| 133 | 55 % | 59 % |

Ces probabilités valent pour un groupe où 29 % des patients ont une infection. Ailleurs, il faut les recalibrer.

## Selon la fréquence des infections dans la consultation

Calcul à partir des mesures ci-dessus, en alertant dès « incertain ».

| Patients infectés | Une alerte est juste | L'absence d'alerte est juste |
|---|---|---|
| 10 % | 12 % | 96 % |
| 30 % | 35 % | 87 % |
| 50 % | 56 % | 75 % |

## Par phototype, en alertant dès « incertain »

| Phototype | Infections trouvées | Fausses alertes |
|---|---|---|
| IV | 105/114, soit 92 % (86 à 96) | 226/288, soit 78 % (73 à 83) |
| V | 59/67, soit 88 % (78 à 94) | 87/146, soit 60 % (51 à 67) |
| VI | 4/5, soit 80 % (38 à 96) | 15/22, soit 68 % (47 à 84) |

## Par maladie : le modèle donne-t-il le bon nom ?

| Maladie | Bien nommée | Spécificité | F1 |
|---|---|---|---|
| non infectieux | 333/472, soit 71 % (66 à 74) | 64 % | 0.76 |
| dermatophytose | 12/26, soit 46 % (29 à 65) | 94 % | 0.32 |
| impetigo | 6/23, soit 26 % (13 à 46) | 95 % | 0.21 |
| folliculite | 19/41, soit 46 % (32 à 61) | 91 % | 0.33 |
| herpes | 4/22, soit 18 % (7 à 39) | 97 % | 0.17 |
| zona | 5/13, soit 38 % (18 à 64) | 97 % | 0.25 |
| molluscum | 1/10, soit 10 % (2 à 40) | 98 % | 0.09 |
| autre infection | 8/58, soit 14 % (7 à 25) | 95 % | 0.16 |

## Ce que ce rapport ne prouve pas

- La référence est l'avis de dermatologues sur photo, sans prélèvement ni examen.
- Aucun médecin n'a été comparé au modèle sur les mêmes photos.
- Les photos ont été envoyées par des volontaires aux États-Unis, pas en Afrique.
- Les cas où une infection est citée sans arriver en tête sont exclus. La vraie vie est plus difficile.
- Les découpages partagent des patients d'apprentissage : l'intervalle de confiance est un peu trop étroit.

**Prototype de recherche : ne pas utiliser pour un patient.**
