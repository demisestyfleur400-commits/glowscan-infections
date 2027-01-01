# Rapport clinique du modèle infections : référence, peaux IV à VI

665 patients de phototype IV à VI ou Monk 6 et plus, dont 193 avec une infection. Validation croisée par patient en 5 découpages : chacun est testé une fois, par un modèle qui ne l'a jamais vu.

**Distinguer infection et non infection :** AUROC moyenne 0.63 (0.57 à 0.68), de 0.56 à 0.68 selon le découpage. Le hasard donne 0,50.

## Deux réglages

Moyenne des découpages, avec l'intervalle de confiance à 95 %. Les seuils sont choisis sur la validation.

| Réglage | Sensibilité (infections trouvées) | Spécificité (non-infections laissées tranquilles) | Quand il alerte, il a raison |
|---|---|---|---|
| Alerter dès « incertain » | 90 % (82 à 97) | 17 % (9 à 25) | 173/565, soit 31 % (27 à 35) |
| Alerter si « probable » | 21 % (9 à 33) | 92 % (87 à 96) | 41/81, soit 51 % (40 à 61) |

## Ce que veut dire chaque réponse

| Réponse | Patients | Vraie infection |
|---|---|---|
| probable | 81 | 41/81, soit 51 % (40 à 61) |
| incertain | 484 | 132/484, soit 27 % (23 à 31) |
| peu probable | 100 | 20/100, soit 20 % (13 à 29) |

## Les probabilités sont-elles justes ?

Écart moyen entre probabilité annoncée et fréquence réelle : 3 points.

| Patients | Probabilité annoncée | Infections réelles |
|---|---|---|
| 133 | 16 % | 22 % |
| 133 | 23 % | 20 % |
| 133 | 28 % | 23 % |
| 133 | 33 % | 34 % |
| 133 | 47 % | 47 % |

Ces probabilités valent pour un groupe où 29 % des patients ont une infection. Ailleurs, il faut les recalibrer.

## Selon la fréquence des infections dans la consultation

Calcul à partir des mesures ci-dessus, en alertant dès « incertain ».

| Patients infectés | Une alerte est juste | L'absence d'alerte est juste |
|---|---|---|
| 10 % | 11 % | 94 % |
| 30 % | 32 % | 79 % |
| 50 % | 52 % | 62 % |

## Par phototype, en alertant dès « incertain »

| Phototype | Infections trouvées | Fausses alertes |
|---|---|---|
| IV | 103/114, soit 90 % (84 à 95) | 243/288, soit 84 % (80 à 88) |
| V | 60/67, soit 90 % (80 à 95) | 119/146, soit 82 % (74 à 87) |
| VI | 3/5, soit 60 % (23 à 88) | 17/22, soit 77 % (57 à 90) |

## Par maladie : le modèle donne-t-il le bon nom ?

| Maladie | Bien nommée | Spécificité | F1 |
|---|---|---|---|
| non infectieux | 387/472, soit 82 % (78 à 85) | 33 % | 0.78 |
| dermatophytose | 0/26, soit 0 % (0 à 13) | 99 % | 0.00 |
| impetigo | 4/23, soit 17 % (7 à 37) | 96 % | 0.15 |
| folliculite | 4/41, soit 10 % (4 à 23) | 98 % | 0.14 |
| herpes | 0/22, soit 0 % (0 à 15) | 99 % | 0.00 |
| zona | 0/13, soit 0 % (0 à 23) | 98 % | 0.00 |
| molluscum | 0/10, soit 0 % (0 à 28) | 100 % | 0.00 |
| autre infection | 12/58, soit 21 % (12 à 33) | 89 % | 0.18 |

## Ce que ce rapport ne prouve pas

- La référence est l'avis de dermatologues sur photo, sans prélèvement ni examen.
- Aucun médecin n'a été comparé au modèle sur les mêmes photos.
- Les photos ont été envoyées par des volontaires aux États-Unis, pas en Afrique.
- Les cas où une infection est citée sans arriver en tête sont exclus. La vraie vie est plus difficile.
- Les découpages partagent des patients d'apprentissage : l'intervalle de confiance est un peu trop étroit.

**Prototype de recherche : ne pas utiliser pour un patient.**
