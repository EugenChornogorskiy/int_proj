import torch
import torch.nn as nn
from torchvision import models


class StarWarsClassifiertrans(nn.Module):

    def __init__(self, num_classes=42):

        super(StarWarsClassifiertrans, self).__init__()
 
        self.model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
 
        for param in self.model.parameters():
            param.requires_grad = False
 
        in_features = self.model.fc.in_features

        self.model.fc = nn.Sequential(

            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.4),

            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.model(x)