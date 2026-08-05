# Importe les couches et outils de base pour construire le reseau de neurones
import torch.nn as nn
# Importe les fonctions d'activation et de traitement utilisees dans forward.
import torch.nn.functional as F

# Definition du reseau convolutionnel pour la classification MNIST.
class ReseauCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5) # Premiere convolution pour extraire des motifs simples des images.
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5) # Deuxieme convolution pour apprendre des motifs plus complexes.
        self.conv2_drop = nn.Dropout2d() # pour reduire le surapprentissage pendant lentrainement.
        self.fc1 = nn.Linear(320, 50) # Premiere couche dense
        self.fc2 = nn.Linear(50, 10) # Couche de sortie qui donne une classe parmi les 10 chiffres

    def forward(self, entrees): # Decrit le passage des donnees a travers le reseau
        entrees = F.relu(F.max_pool2d(self.conv1(entrees), 2)) # Extraction des premieres caracteristiques puis reduction de la taille.
        entrees = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(entrees)), 2)) # deuxieme bloc convolutionnel avec dropout et pooling
        entrees = entrees.view(-1, 320) # Aplatissement des cartes de caracteristiques pour les couches denses
        entrees = F.relu(self.fc1(entrees)) #1 ere couche fully connected avec activation ReLU
        entrees = F.dropout(entrees, training=self.training) # Applique un dropout pendant lentrainement pour mieux generaliser.
        entrees = self.fc2(entrees) # calcule les scores finaux pour chaque chiffre
        return entrees # Renvoie les scores bruts pour la classification
