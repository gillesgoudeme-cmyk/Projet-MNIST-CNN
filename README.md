# Projet MNIST CNN

Projet PyTorch pour la reconnaissance des chiffres manuscrits MNIST avec un reseau de neurones convolutionnel simple.

Le depot a ete organise pour etre:

- facile a lire
- facile a relancer
- facile a presenter en evaluation
- decoupe en plusieurs modules plutot qu'en un seul gros fichier

## Objectif

L'objectif est de:

1. charger le dataset MNIST
2. entrainer un CNN
3. tester le modele sur les donnees de test
4. sauvegarder les resultats
5. faire une prediction sur une image externe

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

## Role de chaque fichier

### `src/config.py`
Contient les constantes globales:

- racine du projet
- dossier des donnees
- dossier des artefacts
- chemins de sortie
- graine aleatoire
- taille des lots
- nombre d'epochs
- taux d'apprentissage

### `src/data.py`
Prepare le dataset MNIST:

- telecharge MNIST avec `torchvision`
- applique `ToTensor()`
- retourne les `DataLoader` d entrainement et de test

### `src/model.py`
Definit le reseau convolutionnel `ReseauCNN`.

Le modele contient:

- 2 couches convolutionnelles
- 1 dropout
- 2 couches fully connected

### `src/train.py`
Lance l entrainement du modele.

Il:

- fixe la graine
- charge les donnees
- cree le modele
- choisit `Adam`
- choisit `CrossEntropyLoss`
- fait la boucle d entrainement
- evalue le modele a chaque epoch
- sauvegarde le modele dans `artifacts/model.pt`
- sauvegarde les courbes `loss.png` et `accuracy.png`

### `src/evaluate.py`
Charge le modele sauvegarde et calcule:

- l accuracy globale
- la matrice de confusion

La matrice est ensuite sauvegardee dans `artifacts/confusion_matrix.png`.

### `src/predict.py`
Charge le modele et fait une prediction sur une image externe.

L image est:

- lue en niveaux de gris
- redimensionnee en `28 x 28`
- normalisee
- passee au reseau

### `src/__init__.py`
Peut rester vide. Il sert juste a faire de `src` un package Python.

## Fichiers generes

Le dossier `artifacts/` contient les resultats produits par le code:

- `model.pt`
- `loss.png`
- `accuracy.png`
- `confusion_matrix.png`

Le dossier `reports/` contient le rapport final en PDF.

## Commandes a lancer

### Entrainement
```bash
python -m src.train
```

### Evaluation
```bash
python -m src.evaluate
```

### Prediction sur une image
```bash
python -m src.predict --image chemin/vers/image.png
```

## Installation

```bash
pip install -r requirements.txt
```

## Dependances

Le projet utilise principalement:

- torch
- torchvision
- numpy
- matplotlib
- scikit-learn
- tqdm
- opencv-python
- torchsummary

## Logique du projet

Le flux est le suivant:

1. `src/data.py` prepare MNIST
2. `src/model.py` definit le CNN
3. `src/train.py` entraine le modele
4. `src/evaluate.py` teste le modele
5. `src/predict.py` fait une prediction manuelle

## Notes

- les dossiers `artifacts/` et `reports/` sont gardes avec des fichiers `.gitkeep`
- `src/__pycache__/` ne doit pas etre versionne
- `.vscode/` reste local et ne doit pas partir sur GitHub
- le projet a ete pense pour avoir plusieurs commits propres et lisibles

## Rapport final

Le rapport attendu est court, sur une page maximum, et doit presenter:

- le probleme traite
- la methode utilisee
- l architecture du modele
- les resultats
- une courte conclusion
