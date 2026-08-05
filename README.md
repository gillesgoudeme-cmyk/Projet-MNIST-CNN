# Projet MNIST CNN

Projet PyTorch pour la reconnaissance des chiffres manuscrits MNIST avec un réseau de neurones convolutionnel simple.

Le dépôt a été organisé pour être :

- facile à lire
- facile à relancer
- facile à présenter en évaluation
- découpé en plusieurs modules plutôt qu’en un seul gros fichier

## Objectif

L’objectif est de :

1. charger le dataset MNIST
2. entraîner un CNN
3. tester le modèle sur les données de test
4. sauvegarder les résultats
5. faire une prédiction sur une image externe

## Arborescence

```text
mnist-cnn-project/
README.md
requirements.txt
.gitignore
src/
  __init__.py
  config.py
  data.py
  model.py
  train.py
  evaluate.py
  predict.py
artifacts/
  .gitkeep
reports/
  .gitkeep
```

## Rôle de chaque fichier

### `src/config.py`
Contient les constantes globales :

- racine du projet
- dossier des données
- dossier des artefacts
- chemins de sortie
- graine aléatoire
- taille des lots
- nombre d’epochs
- taux d’apprentissage

### `src/data.py`
Prépare le dataset MNIST :

- télécharge MNIST avec `torchvision`
- applique `ToTensor()`
- retourne les `DataLoader` d’entraînement et de test

### `src/model.py`
Définit le réseau convolutionnel `ReseauCNN`.

Le modèle contient :

- 2 couches convolutionnelles
- 1 dropout
- 2 couches fully connected

### `src/train.py`
Lance l’entraînement du modèle.

Il :

- fixe la graine
- charge les données
- crée le modèle
- choisit `Adam`
- choisit `CrossEntropyLoss`
- fait la boucle d’entraînement
- évalue le modèle à chaque epoch
- sauvegarde le modèle dans `artifacts/model.pt`
- sauvegarde les courbes `loss.png` et `accuracy.png`

### `src/evaluate.py`
Charge le modèle sauvegardé et calcule :

- l’accuracy globale
- la matrice de confusion

La matrice est ensuite sauvegardée dans `artifacts/confusion_matrix.png`.

### `src/predict.py`
Charge le modèle et fait une prédiction sur une image externe.

L’image est :

- lue en niveaux de gris
- redimensionnée en `28 x 28`
- normalisée
- passée au réseau

### `src/__init__.py`
Peut rester vide. Il sert juste à faire de `src` un package Python.

## Fichiers générés

Le dossier `artifacts/` contient les résultats produits par le code :

- `model.pt`
- `loss.png`
- `accuracy.png`
- `confusion_matrix.png`

Le dossier `reports/` contient le rapport final en PDF.

## Commandes à lancer

### Entraînement
```bash
python -m src.train
```

### Évaluation
```bash
python -m src.evaluate
```

### Prédiction sur une image
```bash
python -m src.predict --image chemin/vers/image.png
```

## Installation

```bash
pip install -r requirements.txt
```

## Dépendances

Le projet utilise principalement :

- torch
- torchvision
- numpy
- matplotlib
- scikit-learn
- tqdm
- opencv-python
- torchsummary

## Logique du projet

Le flux est le suivant :

1. `src/data.py` prépare MNIST
2. `src/model.py` définit le CNN
3. `src/train.py` entraîne le modèle
4. `src/evaluate.py` teste le modèle
5. `src/predict.py` fait une prédiction manuelle

## Notes

- les dossiers `artifacts/` et `reports/` sont gardés avec des fichiers `.gitkeep`
- `src/__pycache__/` ne doit pas être versionné
- `.vscode/` reste local et ne doit pas partir sur GitHub
- le projet a été pensé pour avoir plusieurs commits propres et lisibles

## Rapport final

Le rapport attendu est court, sur une page maximum, et doit présenter :

- le problème traité
- la méthode utilisée
- l’architecture du modèle
- les résultats
- une courte conclusion

