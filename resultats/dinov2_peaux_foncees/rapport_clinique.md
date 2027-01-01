# Rapport clinique du modèle infections : témoin DINOv2, peaux IV à VI

665 patients de phototype IV à VI ou Monk 6 et plus, dont 193 avec une infection. Validation croisée par patient en 5 découpages : chacun est testé une fois, par un modèle qui ne l'a jamais vu.

**Distinguer infection et non infection :** AUROC moyenne 0.65 (0.59 à 0.71), de 0.60 à 0.72 selon le découpage. Le hasard donne 0,50.

## Deux réglages

Moyenne des découpages, avec l'intervalle de confiance à 95 %. Les seuils sont choisis sur la validation.

| Réglage | Sensibilité (infections trouvées) | Spécificité (non-infections laissées tranquilles) | Quand il alerte, il a raison |
|---|---|---|---|
| Alerter dès « incertain » | 91 % (82 à 99) | 20 % (11 à 28) | 175/554, soit 32 % (28 à 36) |
| Alerter si « probable » | 27 % (20 à 34) | 89 % (82 à 96) | 52/104, soit 50 % (41 à 59) |

## Ce que veut dire chaque réponse

| Réponse | Patients | Vraie infection |
|---|---|---|
| probable | 104 | 52/104, soit 50 % (41 à 59) |
| incertain | 450 | 123/450, soit 27 % (23 à 32) |
| peu probable | 111 | 18/111, soit 16 % (11 à 24) |

## Les probabilités sont-elles justes ?

Écart moyen entre probabilité annoncée et fréquence réelle : 5 points.

| Patients | Probabilité annoncée | Infections réelles |
|---|---|---|
| 133 | 14 % | 19 % |
| 133 | 23 % | 25 % |
| 133 | 28 % | 20 % |
| 133 | 33 % | 39 % |
| 133 | 48 % | 42 % |

Ces probabilités valent pour un groupe où 29 % des patients ont une infection. Ailleurs, il faut les recalibrer.

## Selon la fréquence des infections dans la consultation

Calcul à partir des mesures ci-dessus, en alertant dès « incertain ».

| Patients infectés | Une alerte est juste | L'absence d'alerte est juste |
|---|---|---|
| 10 % | 11 % | 95 % |
| 30 % | 33 % | 83 % |
| 50 % | 53 % | 68 % |

## Par phototype, en alertant dès « incertain »

| Phototype | Infections trouvées | Fausses alertes |
|---|---|---|
| IV | 103/114, soit 90 % (84 à 95) | 236/288, soit 82 % (77 à 86) |
| V | 61/67, soit 91 % (82 à 96) | 111/146, soit 76 % (68 à 82) |
| VI | 4/5, soit 80 % (38 à 96) | 18/22, soit 82 % (61 à 93) |

## Par maladie : le modèle donne-t-il le bon nom ?

| Maladie | Bien nommée | Spécificité | F1 |
|---|---|---|---|
| non infectieux | 431/472, soit 91 % (88 à 94) | 23 % | 0.82 |
| dermatophytose | 1/26, soit 4 % (1 à 19) | 98 % | 0.05 |
| impetigo | 0/23, soit 0 % (0 à 14) | 100 % | 0.00 |
| folliculite | 5/41, soit 12 % (5 à 26) | 98 % | 0.18 |
| herpes | 3/22, soit 14 % (5 à 33) | 98 % | 0.16 |
| zona | 0/13, soit 0 % (0 à 23) | 99 % | 0.00 |
| molluscum | 0/10, soit 0 % (0 à 28) | 100 % | 0.00 |
| autre infection | 6/58, soit 10 % (5 à 21) | 96 % | 0.14 |

## Ce que ce rapport ne prouve pas

- La référence est l'avis de dermatologues sur photo, sans prélèvement ni examen.
- Aucun médecin n'a été comparé au modèle sur les mêmes photos.
- Les photos ont été envoyées par des volontaires aux États-Unis, pas en Afrique.
- Les cas où une infection est citée sans arriver en tête sont exclus. La vraie vie est plus difficile.
- Les découpages partagent des patients d'apprentissage : l'intervalle de confiance est un peu trop étroit.

**Prototype de recherche : ne pas utiliser pour un patient.**
