# Versions des logiciels

## Ce qui est établi

| Étape | Environnement |
|---|---|
| Entraînement du modèle publié | Python 3.12 et PyTorch 2.8.0 (cu128), lus dans le fichier .onnx. timm 1.0.31 ou 1.0.32, déduit des numéros de ligne que ce fichier contient et des dates de sortie |
| Analyses de l'article (`infections/analyses.py`) et tests | Python 3.12.3 et les versions de `requirements-verifie.txt`, sous Linux, sans carte graphique |

## Ce qui n'a pas été noté

Les 5 découpages des deux versions comparées ont été entraînés sur Google Colab, avec carte graphique, le 31 décembre 2026.
Les versions installées ce jour-là et le modèle de la carte n'ont pas été enregistrés. La version exacte de timm et celles des
autres bibliothèques du modèle publié non plus. Le témoin DINOv2 n'a pas été recalculé avec les versions ci-dessous.

Un nouvel entraînement peut donc donner des chiffres un peu différents. Les analyses, elles, partent des réponses enregistrées
dans `resultats/predictions` et redonnent les mêmes résultats.

## Installer les versions vérifiées

```bash
pip install -r requirements-verifie.txt
pip install --no-deps -e .
python -m pytest
```
