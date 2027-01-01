# Modèle infections GlowScan

**Prototype de recherche. Ne pas utiliser pour un patient.** Ce n'est pas un dispositif médical.

- **Entrée :** une photo de peau. **Sortie :** un score pour chaque classe (non_infectieux, dermatophytose, impetigo, folliculite, herpes, zona, molluscum, autre_infection).
- **Architecture :** ConvNeXt-Small, réentraîné pendant 3 époque(s) à partir des poids publiés par Meta.
- **Apprentissage :** 1352 photos SCIN de phototype IV à VI ou Monk 6 et plus, plus 2350 photos de phototype I à III ou non renseigné, à l'apprentissage seulement.

## Qualité mesurée

665 patients à peau foncée, dont 193 avec une infection. Moyenne de 5 découpages par
patient, avec l'intervalle de confiance à 95 %. Les peaux claires ne servent jamais à la mesure.

| Mesure | Résultat |
|---|---|
| AUROC, infection ou non | 0.73 (0.70 à 0.76) |
| Sensibilité en alertant dès « incertain » | 91 % (86 à 95) |
| Spécificité en alertant dès « incertain » | 27 % (20 à 34) |
| Sensibilité en alertant si « probable » | 36 % (31 à 41) |
| Spécificité en alertant si « probable » | 90 % (87 à 93) |

Le modèle livré a appris avec tous les patients. Il n'a donc pas de test à lui : ces mesures sont celles des 5 modèles
entraînés de la même façon. Détail par maladie et par phototype : `rapport_clinique.md`.

## Passer du score à la réponse

Score d'infection = 1 moins la probabilité de « non_infectieux ». Probabilité calibrée = sigmoïde de
`pente × logit(score) + ordonnee`, avec les valeurs de `calibration.json`. À partir de 0.442 : probable.
À partir de 0.164 : incertain. En dessous : peu probable.

## Limites

- Les photos viennent de volontaires aux États-Unis, pas d'Afrique.
- Les étiquettes sont des avis de dermatologues sur photo, sans prélèvement.
- La plupart des maladies ont trop peu de patients pour que leur nom soit fiable.
- « Peu probable » ne veut pas dire « pas d'infection ».
