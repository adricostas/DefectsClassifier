import torch
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from torch.utils.data import DataLoader
from torchvision import transforms
from src.dataset import NEUDataset
from src.model import get_model

def evaluate_and_plot():
    # 1. Setup and Load Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Define the same transforms used for validation
    data_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Load the Test Set
    test_dataset = NEUDataset(root_dir='data/NEU-DET/validation/images', transform=data_transforms)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # Load architecture and weights
    num_classes = len(test_dataset.class_to_idx)
    model = get_model(num_classes)
    model.load_state_dict(torch.load("steel_defect_model.pth", map_location=device))
    model.to(device)
    model.eval()

    all_preds = []
    all_labels = []

    # 2. Collect all predictions
    print("Evaluating on Test Set...")
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 3. Generate Metrics
    class_names = list(test_dataset.class_to_idx.keys())
    
    # Print a detailed report (Precision, Recall, F1-Score)
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))

    # 4. Plot Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title('Confusion Matrix - Steel Defect Classification')
    
    # Save the plot for your GitHub portfolio
    plt.savefig("confusion_matrix.png")
    print("Confusion matrix saved as 'confusion_matrix.png'")
    plt.show()

if __name__ == "__main__":
    evaluate_and_plot()