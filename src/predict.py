import argparse

import cv2
import torch

from .config import CHEMIN_MODELE
from .model import ReseauCNN


def predire_image(chemin_image: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modele = ReseauCNN().to(device)
    modele.load_state_dict(torch.load(CHEMIN_MODELE, map_location=device))
    modele.eval()

    image = cv2.imread(chemin_image, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Image introuvable: {chemin_image}")

    image = cv2.resize(image, (28, 28))
    tenseur = torch.from_numpy(image).float() / 255.0
    tenseur = tenseur.unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        sorties = modele(tenseur)
        prediction = sorties.argmax(dim=1).item()

    print(prediction)
    return prediction


def main():
    analyseur = argparse.ArgumentParser()
    analyseur.add_argument("--image", required=True)
    arguments = analyseur.parse_args()
    predire_image(arguments.image)


if __name__ == "__main__":
    main()
