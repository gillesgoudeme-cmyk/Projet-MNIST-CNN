from pathlib import Path

RACINE_PROJET = Path(__file__).resolve().parent.parent
DOSSIER_DONNEES = RACINE_PROJET / "Datasets" / "mnist"
DOSSIER_ARTIFACTS = RACINE_PROJET / "artifacts"
CHEMIN_MODELE = DOSSIER_ARTIFACTS / "model.pt"
CHEMIN_COURBE_PERTE = DOSSIER_ARTIFACTS / "loss.png"
CHEMIN_COURBE_ACCURACY = DOSSIER_ARTIFACTS / "accuracy.png"
CHEMIN_MATRICE_CONFUSION = DOSSIER_ARTIFACTS / "confusion_matrix.png"

URL_MNIST_IMAGES_ENTRAINEMENT = "http://yann.lecun.com/exdb/mnist/train-images-idx3-ubyte.gz"
URL_MNIST_LABELS_ENTRAINEMENT = "http://yann.lecun.com/exdb/mnist/train-labels-idx1-ubyte.gz"
URL_MNIST_IMAGES_TEST = "http://yann.lecun.com/exdb/mnist/t10k-images-idx3-ubyte.gz"
URL_MNIST_LABELS_TEST = "http://yann.lecun.com/exdb/mnist/t10k-labels-idx1-ubyte.gz"

GRAINE = 42
TAILLE_LOT = 64
NOMBRE_EPOCHS = 5
TAUX_APPRENTISSAGE = 0.001
