from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .config import DOSSIER_DONNEES, TAILLE_LOT


def charger_mnist():
    transformation = transforms.Compose(
        [
            transforms.ToTensor(),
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


def construire_chargeurs_donnees(taille_lot: int = TAILLE_LOT):
    train_dataset, test_dataset = charger_mnist()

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
