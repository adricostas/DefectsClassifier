from torchvision import models
import torch.nn as nn

def get_model(num_classes):
    #Load ResNet18 with pretrained weights
    model = models.resnet18(weights='DEFAULT')

    #Freeze first layers to only train the last one
    for param in model.parameters():
        param.requires_grad = False
    

    #Change the last layer
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    return model