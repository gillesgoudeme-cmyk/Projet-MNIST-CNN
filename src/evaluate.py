import matplotlib.pyplot as plt
import torch
from sklearn.metrics import confusion_matrix

from .config import CHEMIN_MATRICE_CONFUSION, CHEMIN_MODELE
from .data import construire_chargeurs_donnees
from .model import ReseauCNN


def evaluer():
    _, chargeur_test = construire_chargeurs_donnees()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    modele = ReseauCNN().to(device)
    modele.load_state_dict(torch.load(CHEMIN_MODELE, map_location=device))
    modele.eval()

    toutes_predictions = []
    toutes_cibles = []

    with torch.no_grad():
        for donnees, cibles in chargeur_test:
            donnees = donnees.to(device)
            sorties = modele(donnees)
            predictions = sorties.argmax(dim=1).cpu()
            toutes_predictions.extend(predictions.tolist())
            toutes_cibles.extend(cibles.tolist())

    matrice_confusion = confusion_matrix(toutes_cibles, toutes_predictions)
    accuracy = (
        (torch.tensor(toutes_predictions) == torch.tensor(toutes_cibles))
        .float()
        .mean()
        .item()
    )
    print(f"Accuracy: {accuracy:.4f}")
    print(matrice_confusion)

    plt.figure(figsize=(6, 6))
    plt.imshow(matrice_confusion, cmap="Blues")
    plt.colorbar()
    plt.title("Matrice de confusion")
    plt.xlabel("Prevu")
    plt.ylabel("Vrai")
    plt.savefig(CHEMIN_MATRICE_CONFUSION, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    evaluer()
