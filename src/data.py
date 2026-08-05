from torch.utils.data import DataLoader  # Sert a charger les donnees par lots.
from torchvision import datasets, transforms  # Sert a telecharger et preparer MNIST.

from .config import DOSSIER_DONNEES, TAILLE_LOT  # Dossier des donnees et taille des lots.


def charger_mnist():  # Charge les donnees MNIST d'entrainement et de test.
    transformation = transforms.Compose(
        [
            transforms.ToTensor(),  # Convertit l'image en tenseur et normalise entre 0 et 1.
        ]
    )

    train_dataset = datasets.MNIST(
        root=str(DOSSIER_DONNEES),
        train=True,
        download=True,
        transform=transformation,
    )
    test_dataset = datasets.MNIST(
        root=str(DOSSIER_DONNEES),
        train=False,
        download=True,
        transform=transformation,
    )
    return train_dataset, test_dataset


def construire_chargeurs_donnees(taille_lot: int = TAILLE_LOT):  # Prepare les chargeurs d'entrainement et de test.
    train_dataset, test_dataset = charger_mnist()  # Recupere les deux ensembles MNIST.

    chargeur_entrainement = DataLoader(
        train_dataset,
        batch_size=taille_lot,
        shuffle=True,
    )
    chargeur_test = DataLoader(
        test_dataset,
        batch_size=taille_lot,
        shuffle=False,
    )
    return chargeur_entrainement, chargeur_test
