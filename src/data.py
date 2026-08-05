import gzip # Pour décompresser les fichiers MNIST
import hashlib # Pour créer un nom unique pour chaque fichier téléchargé
from pathlib import Path # Pour manipuler les chemins

import numpy as np
import requests # Pour télécharger les fichiers depuis Internet 
import torch # Pour convertir les données en tenseurs PyTorch.
from torch.utils.data import DataLoader, TensorDataset # Pour charger les données par lots et à associer les images avec leurs labels.

from .config import (
    DOSSIER_DONNEES,
    TAILLE_LOT,
    URL_MNIST_IMAGES_ENTRAINEMENT,
    URL_MNIST_IMAGES_TEST,
    URL_MNIST_LABELS_ENTRAINEMENT,
    URL_MNIST_LABELS_TEST,
)


def telecharger_octets(url: str, dossier_donnees: Path = DOSSIER_DONNEES) -> np.ndarray:
    dossier_donnees.mkdir(parents=True, exist_ok=True)
    chemin_fichier = dossier_donnees / hashlib.md5(url.encode("utf-8")).hexdigest()

    if chemin_fichier.is_file():
        donnees = chemin_fichier.read_bytes()
    else:
        donnees = requests.get(url, timeout=60).content
        chemin_fichier.write_bytes(donnees)

    return np.frombuffer(gzip.decompress(donnees), dtype=np.uint8).copy()


def charger_mnist():
    images_entrainement = telecharger_octets(URL_MNIST_IMAGES_ENTRAINEMENT)[0x10:].reshape((-1, 28, 28))
    labels_entrainement = telecharger_octets(URL_MNIST_LABELS_ENTRAINEMENT)[8:]
    images_test = telecharger_octets(URL_MNIST_IMAGES_TEST)[0x10:].reshape((-1, 28, 28))
    labels_test = telecharger_octets(URL_MNIST_LABELS_TEST)[8:]
    return images_entrainement, labels_entrainement, images_test, labels_test


def construire_chargeurs_donnees(taille_lot: int = TAILLE_LOT):
    images_entrainement, labels_entrainement, images_test, labels_test = charger_mnist()

    images_entrainement = np.expand_dims(images_entrainement, axis=1) / 255.0
    images_test = np.expand_dims(images_test, axis=1) / 255.0

    tenseurs_entrainement = torch.from_numpy(images_entrainement).float()
    etiquettes_entrainement = torch.from_numpy(labels_entrainement).long()
    tenseurs_test = torch.from_numpy(images_test).float()
    etiquettes_test = torch.from_numpy(labels_test).long()

    chargeur_entrainement = DataLoader(
        TensorDataset(tenseurs_entrainement, etiquettes_entrainement),
        batch_size=taille_lot,
        shuffle=True,
    )
    chargeur_test = DataLoader(
        TensorDataset(tenseurs_test, etiquettes_test),
        batch_size=taille_lot,
        shuffle=False,
    )
    return chargeur_entrainement, chargeur_test
