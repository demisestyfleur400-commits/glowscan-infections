# Sources et licences

Ce modèle n'est ni approuvé ni soutenu par Google, Meta ou les auteurs des données.

- **SCIN (Skin Condition Image Network)**, Google LLC et Stanford Medicine. Données : <https://github.com/google-research-datasets/scin>. Licence, avec exclusion de garantie :
  SCIN Data Use License, <https://github.com/google-research-datasets/scin/blob/main/LICENSE>. Modifications : photos triées, dédoublonnées, réduites et
  étiquettes regroupées pour l'apprentissage. Aucune photo n'est jointe. Les fichiers de
  `resultats/predictions` reprennent les identifiants de cas, les phototypes et les étiquettes regroupées de SCIN. Toute tentative d'identifier une personne
  est interdite.
- **ConvNeXt**, Meta. Poids de départ : <https://github.com/facebookresearch/ConvNeXt>, modifiés par réentraînement. Licence ci-dessous.
- **ImageNet** a servi à Meta pour entraîner les poids de départ. Ses images sont réservées à la recherche non
  commerciale ; ses conditions ne parlent pas des modèles. Avis juridique à demander avant un usage commercial.

## Licence de ConvNeXt

```
MIT License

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
SOFTWARE.
```
