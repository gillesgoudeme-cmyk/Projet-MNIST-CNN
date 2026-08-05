from pathlib import Path

RACINE_PROJET = Path(__file__).resolve().parent.parent 
DOSSIER_DONNEES = RACINE_PROJET / "Datasets" / "mnist"  # Dossier où sera stocké les données MNIST
DOSSIER_ARTIFACTS = RACINE_PROJET / "artifacts" # Dossier où seront stockés les résultats du projet 
CHEMIN_MODELE = DOSSIER_ARTIFACTS / "model.pt" # Chemin du modèle Pytorch sauvegardé
CHEMIN_COURBE_PERTE = DOSSIER_ARTIFACTS / "loss.png" # Chemin de l'image de la courbe de perte
CHEMIN_COURBE_ACCURACY = DOSSIER_ARTIFACTS / "accuracy.png" # Chemin de l'image de la courbe d'accuracy
CHEMIN_MATRICE_CONFUSION = DOSSIER_ARTIFACTS / "confusion_matrix.png" # Chemin de l'image de la matrice de confusion

URL_MNIST_IMAGES_ENTRAINEMENT = "http://yann.lecun.com/exdb/mnist/train-images-idx3-ubyte.gz" # Images + labels données d'entrainement
URL_MNIST_LABELS_ENTRAINEMENT = "http://yann.lecun.com/exdb/mnist/train-labels-idx1-ubyte.gz" 
URL_MNIST_IMAGES_TEST = "http://yann.lecun.com/exdb/mnist/t10k-images-idx3-ubyte.gz"  # Images + labels données de test
URL_MNIST_LABELS_TEST = "http://yann.lecun.com/exdb/mnist/t10k-labels-idx1-ubyte.gz"

GRAINE = 42 # Graine aléatoire
TAILLE_LOT = 64 # Nombre d'images traitées en même temps
NOMBRE_EPOCHS = 5 # Nombre de passages complets sur le jeu d'entrainement
TAUX_APPRENTISSAGE = 0.001 # Vitesse d'apprentissage