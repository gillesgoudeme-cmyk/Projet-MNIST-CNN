import torch.nn as nn
import torch.nn.functional as F


class ReseauCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        self.conv2_drop = nn.Dropout2d()
        self.fc1 = nn.Linear(320, 50)
        self.fc2 = nn.Linear(50, 10)

    def forward(self, entrees):
        entrees = F.relu(F.max_pool2d(self.conv1(entrees), 2))
        entrees = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(entrees)), 2))
        entrees = entrees.view(-1, 320)
        entrees = F.relu(self.fc1(entrees))
        entrees = F.dropout(entrees, training=self.training)
        entrees = self.fc2(entrees)
        return entrees
