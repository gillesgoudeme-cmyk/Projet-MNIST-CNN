import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torchsummary import summary
from tqdm import tqdm

from .config import (
    CHEMIN_COURBE_ACCURACY,
    CHEMIN_COURBE_PERTE,
    CHEMIN_MODELE,
    DOSSIER_ARTIFACTS,
    GRAINE,
    NOMBRE_EPOCHS,
    TAUX_APPRENTISSAGE,
)
from .data import construire_chargeurs_donnees
from .model import ReseauCNN


def fixer_graine(graine: int = GRAINE):
    torch.manual_seed(graine)
    torch.cuda.manual_seed_all(graine)


def entrainer():
    fixer_graine()
    DOSSIER_ARTIFACTS.mkdir(parents=True, exist_ok=True)

    chargeur_entrainement, chargeur_test = construire_chargeurs_donnees()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    modele = ReseauCNN().to(device)
    summary(modele, (1, 28, 28), device=str(device))

    optimisateur = optim.Adam(modele.parameters(), lr=TAUX_APPRENTISSAGE)
    fonction_perte = nn.CrossEntropyLoss()

    pertes_entrainement = []
    pertes_test = []
    accuracies_test = []

    for epoch in range(1, NOMBRE_EPOCHS + 1):
        modele.train()
        perte_courante = 0.0
        barre_entrainement = tqdm(chargeur_entrainement, desc=f"Epoch {epoch}/{NOMBRE_EPOCHS}")

        for donnees, cibles in barre_entrainement:
            donnees = donnees.to(device)
            cibles = cibles.to(device)

            optimisateur.zero_grad()
            sorties = modele(donnees)
            perte = fonction_perte(sorties, cibles)
            perte.backward()
            optimisateur.step()

            perte_courante += perte.item()
            barre_entrainement.set_postfix(perte=perte_courante / len(chargeur_entrainement))

        pertes_entrainement.append(perte_courante / len(chargeur_entrainement))

        modele.eval()
        perte_validation = 0.0
        bons = 0
        total = 0
        with torch.no_grad():
            for donnees, cibles in chargeur_test:
                donnees = donnees.to(device)
                cibles = cibles.to(device)

                sorties = modele(donnees)
                perte = fonction_perte(sorties, cibles)
                perte_validation += perte.item()
                predictions = sorties.argmax(dim=1)
                bons += (predictions == cibles).sum().item()
                total += cibles.size(0)

        perte_test = perte_validation / len(chargeur_test)
        accuracy_test = bons / total
        pertes_test.append(perte_test)
        accuracies_test.append(accuracy_test)
        print(f"Epoch {epoch}: perte_test={perte_test:.4f}, accuracy_test={accuracy_test:.4f}")

    torch.save(modele.state_dict(), CHEMIN_MODELE)
    tracer_courbes(pertes_entrainement, pertes_test, accuracies_test)


def tracer_courbes(pertes_entrainement, pertes_test, accuracies_test):
    plt.figure()
    plt.plot(pertes_entrainement, label="perte entrainement")
    plt.plot(pertes_test, label="perte test")
    plt.legend()
    plt.savefig(CHEMIN_COURBE_PERTE, bbox_inches="tight")
    plt.close()

    plt.figure()
    plt.plot(accuracies_test, label="accuracy test")
    plt.legend()
    plt.savefig(CHEMIN_COURBE_ACCURACY, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    entrainer()
