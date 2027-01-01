# GlowScan infections v0.4

> **Prototype de recherche. Ne pas utiliser pour un patient.** Ce modèle n'est pas un dispositif médical. Il se trompe
> souvent et ne remplace pas l'avis d'un soignant.
>
> **Research prototype. Do not use for patient care.** Not a medical device. An English summary is at the end.

GlowScan infections cherche, sur une photo, si une lésion de peau foncée (phototypes IV à VI) ressemble à une infection.
Le but est d'arriver à un modèle ouvert pour les peaux africaines. **Ce n'est pas encore le cas :** les photos publiques
disponibles viennent de volontaires aux États-Unis.

## Ce que vaut le modèle

Mesure sur 665 patients à peau foncée, dont 193 avec une infection : moyenne de 5 découpages par patient, avec
l'intervalle de confiance à 95 %. Chaque patient est jugé par un modèle qui ne l'a jamais vu.

| Mesure | Résultat |
|---|---|
| AUROC, infection ou non (le hasard donne 0,50) | 0,73 (0,70 à 0,76) |
| Infections trouvées en alertant dès « incertain » | 91 % (86 à 95) |
| Patients sans infection laissés tranquilles à ce réglage | **27 % (20 à 34)** |
| Réponse « probable » juste | 70 sur 117 |
| Réponse « peu probable » fausse | **18 sur 147** |
| Nom exact de la maladie donné | 55 infections sur 193 |

Sans photos de peaux I à III à l'apprentissage, l'AUROC est de 0,63. Ces photos ne servent jamais à la mesure.
Détail par maladie et par phototype : [`resultats/v0.4_peaux_1_a_6`](resultats/v0.4_peaux_1_a_6/rapport_clinique.md).

Le modèle publié a appris avec tous les patients. Il n'a donc pas encore de test indépendant.

## Limites

- Les étiquettes sont des avis de dermatologues sur photo, sans prélèvement.
- Il y a 10 à 41 patients par maladie nommée, et 5 infections seulement sur phototype VI.
- Les cas où l'infection est citée sans arriver en tête sont exclus. La vraie vie est plus difficile.
- Sur 71 patients d'articles médicaux, les versions précédentes avaient une AUROC de 0,56 à 0,65. La v0.4 n'y a pas été
  mesurée.
- Le modèle ne cherche pas les cancers ni les urgences.

## Utiliser

Le modèle est dans `modele/modele_infections.onnx` (99 Mo). Ses poids sont enregistrés en demi-précision pour alléger le
téléchargement : sur 80 photos, l'écart avec l'original est d'au plus 0,002 et aucune réponse ne change.

```bash
pip install -e ".[test]"
(cd modele && sha256sum -c EMPREINTES.sha256)
python -m infections.predict --model modele photo.jpg
```

## Refaire l'entraînement

Les photos et les étiquettes sont téléchargées depuis le stockage public de SCIN. Une carte graphique est conseillée.

```bash
python -m infections.fetch_african_infectious_derm --data data/infections
curl -O https://dl.fbaipublicfiles.com/convnext/convnext_small_22k_1k_224.pth
python -m infections.crossval --data data/infections --weights convnext_small_22k_1k_224.pth --out sorties/reference \
  --reinforce --epochs 12 --patience 4
python -m pytest
```

## Refaire les analyses de l'article

Les réponses des deux versions sur les 665 cas sont dans `resultats/predictions`. Cette commande recalcule les intervalles,
les tests et les résultats par phototype et par sexe, sans photo ni carte graphique :

```bash
mkdir -p data/infections
curl -o data/infections/scin_cases.csv https://storage.googleapis.com/dx-scin-public-data/dataset/scin_cases.csv
python -m infections.analyses --reference resultats/predictions/peaux_foncees_seules.csv \
  --candidate resultats/predictions/avec_peaux_claires.csv --scin data/infections --out resultats/article
```

Le test de McNemar, l'intervalle de Nadeau et Bengio et l'analyse par sexe ont été ajoutés après avoir vu les résultats.
Le témoin DINOv2 est calculé par `infections/frozen.py`, ses résultats sont dans `resultats/dinov2_*`.
Les versions des logiciels, et celles qui n'ont pas été notées, sont dans [ENVIRONNEMENT.md](ENVIRONNEMENT.md).

## Données

- [SCIN](https://github.com/google-research-datasets/scin), photos envoyées par des volontaires et étiquetées par des
  dermatologues. 1 352 photos de phototype IV à VI, ou de teinte Monk 6 et plus, et 2 350 photos de phototype I à III ou
  non renseigné.
- Photos triées : illisibles, trop petites, floues ou en double retirées. Métadonnées EXIF effacées.
- **Aucune photo ni donnée de patient GlowScan n'a servi, et aucune photo n'est publiée ici.**

## Licence

Code et poids : [Apache 2.0](LICENSE). Les sources à citer et leurs conditions sont dans [LICENCES.md](LICENCES.md) :
SCIN (SCIN Data Use License) et ConvNeXt (MIT, Meta). Les poids de départ ont été entraînés sur ImageNet, dont les images
sont réservées à la recherche non commerciale : prends un avis juridique avant un usage commercial.

GlowScan n'est ni approuvé ni soutenu par Google, Meta ou les auteurs des données.

## English summary

Research prototype that estimates whether a skin photo shows an infection, evaluated only on darker skin (Fitzpatrick IV
to VI, or Monk 6 and above). Cross-validated by patient on 665 SCIN cases (193 infections): AUROC 0.73 (95% CI 0.70 to
0.76). At 91% sensitivity, specificity is only 27%. Labels are dermatologists' opinions from photos, and contributors
live in the United States, not Africa. There is no independent test set yet. **Do not use it for patient care.** Code and
weights: Apache 2.0. See [LICENCES.md](LICENCES.md) for the SCIN, ConvNeXt and ImageNet terms.
