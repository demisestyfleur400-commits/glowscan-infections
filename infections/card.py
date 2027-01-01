"""Fiche du modèle et mentions de licence : elles accompagnent toujours les poids."""
from __future__ import annotations

from pathlib import Path

SCIN = "https://github.com/google-research-datasets/scin"
CONVNEXT = "https://github.com/facebookresearch/ConvNeXt"
MIT = """MIT License

Copyright (c) Meta Platforms, Inc. and affiliates.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE."""


def write_card(summary: dict, calibration: dict, classes: list[str], light: int, dark: int, epochs: int, out: Path,
               proprietary: bool = False) -> None:
    def shown(name: str, scale: int = 100, unit: str = " %", digits: int = 0) -> str:
        m = summary["mesures"][name]
        return f"{scale * m['moyenne']:.{digits}f}{unit} ({scale * m['bas']:.{digits}f} à {scale * m['haut']:.{digits}f})"

    added = f", plus {light} photos de phototype I à III ou non renseigné, à l'apprentissage seulement" if light else ""
    own = " Des photos GlowScan validées par un médecin, avec accord recherche, s'y ajoutent." if proprietary else ""
    (out / "FICHE_MODELE.md").write_text(f"""# Modèle infections GlowScan

**Prototype de recherche. Ne pas utiliser pour un patient.** Ce n'est pas un dispositif médical.

- **Entrée :** une photo de peau. **Sortie :** un score pour chaque classe ({", ".join(classes)}).
- **Architecture :** ConvNeXt-Small, réentraîné pendant {epochs} époque(s) à partir des poids publiés par Meta.
- **Apprentissage :** {dark} photos SCIN de phototype IV à VI ou Monk 6 et plus{added}.{own}

## Qualité mesurée

{summary["patients"]} patients à peau foncée, dont {summary["infections"]} avec une infection. Moyenne de 5 découpages par
patient, avec l'intervalle de confiance à 95 %. Les peaux claires ne servent jamais à la mesure.

| Mesure | Résultat |
|---|---|
| AUROC, infection ou non | {shown("auroc", 1, "", 2)} |
| Sensibilité en alertant dès « incertain » | {shown("sensibilite_bas")} |
| Spécificité en alertant dès « incertain » | {shown("specificite_bas")} |
| Sensibilité en alertant si « probable » | {shown("sensibilite_haut")} |
| Spécificité en alertant si « probable » | {shown("specificite_haut")} |

Le modèle livré a appris avec tous les patients. Il n'a donc pas de test à lui : ces mesures sont celles des 5 modèles
entraînés de la même façon. Détail par maladie et par phototype : `rapport_clinique.md`.

## Passer du score à la réponse

Score d'infection = 1 moins la probabilité de « non_infectieux ». Probabilité calibrée = sigmoïde de
`pente × logit(score) + ordonnee`, avec les valeurs de `calibration.json`. À partir de {calibration["seuil_haut"]:.3f} : probable.
À partir de {calibration["seuil_bas"]:.3f} : incertain. En dessous : peu probable.

## Limites

- Les photos viennent de volontaires aux États-Unis, pas d'Afrique.
- Les étiquettes sont des avis de dermatologues sur photo, sans prélèvement.
- La plupart des maladies ont trop peu de patients pour que leur nom soit fiable.
- « Peu probable » ne veut pas dire « pas d'infection ».
""", encoding="utf-8")
    (out / "LICENCES.md").write_text(f"""# Sources et licences

Ce modèle n'est ni approuvé ni soutenu par Google, Meta ou les auteurs des données.

- **SCIN (Skin Condition Image Network)**, Google LLC et Stanford Medicine. Données : <{SCIN}>. Licence, avec exclusion de garantie :
  SCIN Data Use License, <{SCIN}/blob/main/LICENSE>. Modifications : photos triées, dédoublonnées, réduites et
  étiquettes regroupées pour l'apprentissage. Aucune photo n'est jointe. Toute tentative d'identifier une personne
  est interdite.
- **ConvNeXt**, Meta. Poids de départ : <{CONVNEXT}>, modifiés par réentraînement. Licence ci-dessous.
- **ImageNet** a servi à Meta pour entraîner les poids de départ. Ses images sont réservées à la recherche non
  commerciale ; ses conditions ne parlent pas des modèles. Avis juridique à demander avant un usage commercial.

## Licence de ConvNeXt

```
{MIT}
```
""", encoding="utf-8")
