from pathlib import Path  # permet de manipuler les chemins de fichiers proprement

import matplotlib.pyplot as plt  # Sert à tracer et sauvegarder les courbes.
import torch  # Bibliothèque principale PyTorch
import torch.nn as nn  # Importe les couches et outils de base pour construire le réseau de neurones.
import torch.optim as optim  # Importe les optimisateurs pour l'entraînement
from torchsummary import summary  # Affiche le résumé du modèle.
from tqdm import tqdm  # affiche une barre de progression pendant l'entraînement.

from .config import (
    CHEMIN_COURBE_ACCURACY,  # chemin où on va sauvegarder la courbe d'accuracy.
    CHEMIN_COURBE_PERTE,  # Chemin où on va sauvegarder la courbe de perte
    CHEMIN_MODELE,  # Chemin du modèle sauvegardé.
    DOSSIER_ARTIFACTS,  # dossier des résultats du projet
    GRAINE,  # Valeur pour rendre les résultats plus reproductibles.
    NOMBRE_EPOCHS,  # Nombre de passages complets sur les données.
    TAUX_APPRENTISSAGE,  # vitesse d'apprentissage du modèle
)
from .data import construire_chargeurs_donnees  # Charge les données MNIST sous forme de DataLoader.
from .model import ReseauCNN  # importe le réseau convolutionnel.


def fixer_graine(graine: int = GRAINE):  # Fixe la graine pour avoir des résultats plus stables
    torch.manual_seed(graine)  # Fixe la graine côté PyTorch.
    torch.cuda.manual_seed_all(graine)  # fixe aussi la graine pour CUDA si GPU.


def entrainer():  # Fonction principale qui lance l'entraînement du modèle
    fixer_graine()  # On fixe la graine au début.
    DOSSIER_ARTIFACTS.mkdir(parents=True, exist_ok=True)  # Crée le dossier des résultats s'il n'existe pas.

    chargeur_entrainement, chargeur_test = construire_chargeurs_donnees()  # prépare les données d'entraînement et de test.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # Choisit GPU si dispo, sinon CPU

    modele = ReseauCNN().to(device)  # Crée le modèle et l'envoie sur le bon device.
    summary(modele, (1, 28, 28), device=str(device))  # Affiche le résumé du réseau.

    optimisateur = optim.Adam(modele.parameters(), lr=TAUX_APPRENTISSAGE)  # Optimiseur Adam pour mettre à jour les poids.
    fonction_perte = nn.CrossEntropyLoss()  # Fonction de perte pour la classification

    pertes_entrainement = []  # Liste pour stocker les pertes d'entraînement.
    pertes_test = []  # liste pour stocker les pertes de test.
    accuracies_test = []  # Liste pour stocker les accuracies de test.

    for epoch in range(1, NOMBRE_EPOCHS + 1):  # Boucle sur toutes les époques.
        modele.train()  # Met le modèle en mode entraînement.
        perte_courante = 0.0  # Initialise la perte courante.
        barre_entrainement = tqdm(chargeur_entrainement, desc=f"Epoch {epoch}/{NOMBRE_EPOCHS}")  # Barre de progression.

        for donnees, cibles in barre_entrainement:  # Parcourt les lots de données
            donnees = donnees.to(device)  # Envoie les données sur le device.
            cibles = cibles.to(device)  # Envoie les labels sur le device

            optimisateur.zero_grad()  # Remet les gradients à zéro.
            sorties = modele(donnees)  # Fait la propagation avant.
            perte = fonction_perte(sorties, cibles)  # Calcule la perte.
            perte.backward()  # Calcule les gradients
            optimisateur.step()  # Met à jour les poids.

            perte_courante += perte.item()  # Ajoute la perte du lot.
            barre_entrainement.set_postfix(perte=perte_courante / len(chargeur_entrainement))  # Affiche la perte moyenne.

        pertes_entrainement.append(perte_courante / len(chargeur_entrainement))  # Sauvegarde la perte moyenne de l'époque.

        modele.eval()  # Passe le modèle en mode évaluation.
        perte_validation = 0.0  # Initialise la perte de validation.
        bons = 0  # Compte les bonnes prédictions.
        total = 0  # Compte le nombre total d'exemples.
        with torch.no_grad():  # Désactive le calcul des gradients pour le test
            for donnees, cibles in chargeur_test:  # Parcourt les lots de test.
                donnees = donnees.to(device)  # Envoie les données sur le device.
                cibles = cibles.to(device)  # Envoie les labels sur le device.

                sorties = modele(donnees)  # Fait la prédiction.
                perte = fonction_perte(sorties, cibles)  # Calcule la perte sur le test.
                perte_validation += perte.item()  # Ajoute la perte du lot.
                predictions = sorties.argmax(dim=1)  # Récupère la classe la plus probable.
                bons += (predictions == cibles).sum().item()  # Compte les bonnes réponses.
                total += cibles.size(0)  # Ajoute la taille du lot au total.

        perte_test = perte_validation / len(chargeur_test)  # Calcule la perte moyenne de test.
        accuracy_test = bons / total  # Calcule l'accuracy de test.
        pertes_test.append(perte_test)  # Sauvegarde la perte de test.
        accuracies_test.append(accuracy_test)  # Sauvegarde l'accuracy de test.
        print(f"Epoch {epoch}: perte_test={perte_test:.4f}, accuracy_test={accuracy_test:.4f}")  # Affiche les résultats.

    torch.save(modele.state_dict(), CHEMIN_MODELE)  # Sauvegarde les poids du modèle.
    tracer_courbes(pertes_entrainement, pertes_test, accuracies_test)  # Trace et sauvegarde les courbes.


def tracer_courbes(pertes_entrainement, pertes_test, accuracies_test):  # Trace les graphes des résultats
    plt.figure()  # Crée une première figure.
    plt.plot(pertes_entrainement, label="perte entrainement")  # Trace la perte d'entraînement
    plt.plot(pertes_test, label="perte test")  # Trace la perte de test.
    plt.legend()  # Affiche la légende.
    plt.savefig(CHEMIN_COURBE_PERTE, bbox_inches="tight")  # Sauvegarde la courbe de perte
    plt.close()  # Ferme la figure.

    plt.figure()  # Crée une deuxième figure.
    plt.plot(accuracies_test, label="accuracy test")  # Trace l'accuracy de test
    plt.legend()  # Affiche la légende.
    plt.savefig(CHEMIN_COURBE_ACCURACY, bbox_inches="tight")  # Sauvegarde la courbe d'accuracy.
    plt.close()  # Ferme la figure


if __name__ == "__main__":  # Vérifie si le fichier est lancé directement.
    entrainer()  # Lance l'entraînement