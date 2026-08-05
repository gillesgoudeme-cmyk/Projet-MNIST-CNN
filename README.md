# Projet MNIST CNN

Projet PyTorch de reconnaissance des chiffres manuscrits MNIST avec un réseau de neurones convolutionnel simple, découpé en plusieurs modules pour rester lisible, testable et facile à présenter en soutenance.

Ce dépôt a été pensé pour un usage scolaire avec trois objectifs:

- montrer la construction d'un CNN de A à Z
- garder un historique Git propre et progressif
- permettre à quelqu'un d'autre de relancer le projet sans devoir deviner le fonctionnement

## Résumé du projet

Le projet entraîne un modèle sur MNIST, puis permet:

- d'évaluer ses performances sur le jeu de test
- de sauvegarder le modèle entraîné
- de tracer les courbes de perte et d'accuracy
- de prédire un chiffre à partir d'une image externe

Le projet est organisé en modules Python séparés pour éviter le gros fichier unique difficile à relire.

## Ce qui a déjà été fait

La base du projet contient déjà:

- une configuration centralisée dans `src/config.py`
- un chargement de MNIST dans `src/data.py`
- un modèle CNN dans `src/model.py`
- une boucle d'entraînement dans `src/train.py`
- une évaluation avec matrice de confusion dans `src/evaluate.py`
- une prédiction sur image dans `src/predict.py`

Le projet utilise des commentaires simples et un style volontairement direct, pour rester facile à suivre même pour quelqu'un qui débute.

## Arborescence

```text
mnist-cnn-project/
├─ README.md
├─ requirements.txt
├─ .gitignore
├─ src/
│  ├─ __init__.py
│  ├─ config.py
│  ├─ data.py
│  ├─ model.py
│  ├─ train.py
│  ├─ evaluate.py
│  └─ predict.py
├─ artifacts/
│  ├─ .gitkeep
│  ├─ model.pt
│  ├─ loss.png
│  ├─ accuracy.png
│  └─ confusion_matrix.png
├─ reports/
│  └─ .gitkeep
└─ ise_final_project.pdf
```

## Rôle de chaque dossier

### `src/`
Contient tout le code principal du projet.

### `artifacts/`
Contient les fichiers générés par le programme:

- le modèle sauvegardé
- les courbes d'apprentissage
- la matrice de confusion

### `reports/`
Contient le rapport final en PDF.

### `README.md`
Explique le projet, son exécution et sa structure.

### `requirements.txt`
Liste les dépendances Python nécessaires.

### `.gitignore`
Évite de versionner les fichiers temporaires, caches et sorties lourdes.

## Rôle de chaque fichier source

### `src/config.py`
Ce fichier regroupe les constantes du projet:

- chemins des dossiers
- chemins des fichiers générés
- URLs de MNIST
- graine aléatoire
- taille des lots
- nombre d'époques
- taux d'apprentissage

Le but est d'éviter les valeurs dispersées dans plusieurs fichiers.

### `src/data.py`
Ce fichier s'occupe du chargement des données MNIST.

Il:

- télécharge automatiquement MNIST avec `torchvision`
- applique la transformation `ToTensor()`
- crée les ensembles d'entraînement et de test
- retourne deux `DataLoader`

Ce choix est plus stable que de récupérer les fichiers gzip à la main, parce que l'environnement réseau peut parfois renvoyer du HTML à la place des fichiers attendus.

### `src/model.py`
Ce fichier définit le réseau convolutionnel `ReseauCNN`.

L'architecture contient:

- deux couches convolutionnelles
- du pooling
- un dropout
- deux couches fully connected

Le modèle prend une image `1 x 28 x 28` et sort 10 scores, un score par chiffre.

### `src/train.py`
Ce fichier lance l'entraînement.

Il:

- fixe la graine aléatoire
- charge les données
- crée le modèle
- choisit l'optimizer `Adam`
- choisit la fonction de perte `CrossEntropyLoss`
- boucle sur plusieurs époques
- calcule la perte d'entraînement
- évalue le modèle à chaque époque
- sauvegarde les poids du modèle
- trace les courbes de perte et d'accuracy

### `src/evaluate.py`
Ce fichier sert à tester le modèle entraîné.

Il:

- recharge le modèle depuis `artifacts/model.pt`
- parcourt le jeu de test
- calcule l'accuracy globale
- calcule la matrice de confusion
- sauvegarde cette matrice sous forme d'image

### `src/predict.py`
Ce fichier fait l'inférence sur une image externe.

Il:

- recharge le modèle
- lit une image en niveaux de gris
- la redimensionne en `28 x 28`
- applique la même logique d'entrée que MNIST
- affiche la classe prédite

## Flux de fonctionnement

Le pipeline du projet est simple:

1. `src/data.py` prépare MNIST
2. `src/model.py` définit le CNN
3. `src/train.py` entraîne le modèle
4. `src/evaluate.py` mesure les performances
5. `src/predict.py` teste une image donnée manuellement

## Architecture du modèle

Le modèle est volontairement classique:

- `Conv2d(1, 10, kernel_size=5)`
- `Conv2d(10, 20, kernel_size=5)`
- `Dropout2d`
- `Linear(320, 50)`
- `Linear(50, 10)`

Cette architecture est suffisante pour MNIST et reste facile à expliquer à l'oral.

## Choix techniques

### Pourquoi `torchvision` pour les données
La version initiale téléchargeait les fichiers MNIST à la main.  
Dans ce projet, le chargement a été rendu plus robuste avec `torchvision.datasets.MNIST`, ce qui évite les erreurs de décompression et simplifie le code.

### Pourquoi `CrossEntropyLoss`
Le modèle renvoie des scores bruts.  
`CrossEntropyLoss` est adapté à ce type de sortie pour une classification multiclasse.

### Pourquoi un `DataLoader`
Le `DataLoader` permet de:

- découper les données en petits lots
- mélanger l'entraînement
- garder un code d'entraînement plus propre

### Pourquoi une séparation en modules
Le projet est découpé pour que chaque fichier ait un seul rôle:

- données
- modèle
- entraînement
- évaluation
- prédiction

Ça évite le bloc monolithique difficile à maintenir.

## Ce qu'il faut lancer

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

## Dépendances

Le projet repose principalement sur:

- `torch`
- `torchvision`
- `numpy`
- `matplotlib`
- `scikit-learn`
- `tqdm`

L'installation se fait avec:

```bash
pip install -r requirements.txt
```

## Sorties attendues

Après exécution de l'entraînement, le dossier `artifacts/` peut contenir:

- `model.pt`
- `loss.png`
- `accuracy.png`
- `confusion_matrix.png`

## Historique Git

Le projet est pensé pour avoir plusieurs commits lisibles, par exemple:

- configuration initiale
- chargement des données
- modèle CNN
- boucle d'entraînement
- évaluation
- prédiction
- documentation finale

L'idée est que l'historique montre une progression réelle du travail.

## Rapport final

Le dossier `reports/` est réservé au rendu final en PDF.  
Le rapport attendu est court, clair et centré sur:

- le problème traité
- l'architecture choisie
- les résultats obtenus
- une courte conclusion

## Notes pratiques

- `src/__init__.py` peut rester vide
- les dossiers `artifacts/` et `reports/` contiennent des `.gitkeep` pour rester dans Git
- les fichiers `__pycache__/` ne doivent pas être versionnés
- les fichiers temporaires et les résultats lourds sont exclus via `.gitignore`

## Pour aller plus loin

Si tu veux améliorer le projet ensuite, les prochaines pistes naturelles sont:

- ajouter une matrice de confusion plus visuelle
- afficher quelques prédictions correctes et incorrectes
- ajouter des tests simples sur la forme des tenseurs
- documenter les résultats finaux dans le rapport PDF

