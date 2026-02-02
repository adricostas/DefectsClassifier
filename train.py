import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from src.dataset import NEUDataset
from src.model import get_model

def train():
    #Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")

    #Define image transformations for training and validation
    data_transforms = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    full_dataset = NEUDataset(root_dir='data/NEU-DET/train/images', transform = data_transforms)
    train_size = int(0.8*len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle = True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle = True)

    # 2. Load the external "validation" folder as our final TEST SET
    # This set remains untouched until the very end
    test_dataset = NEUDataset(root_dir='data/NEU-DET/validation/images', transform=data_transforms)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    #Initialize model, loss function and optimizer
    num_classes = len(full_dataset.class_to_idx)
    model = get_model(num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr = 0.001)

    epochs = 5
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
        
        
        # --- PHASE 2: VALIDATION  ---
        model.eval() 
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad(): 
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                # Calcular precisión de validación
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        print(f"Epoch {epoch+1} | Train Loss: {train_loss/len(train_loader):.4f} | "
            f"Val Loss: {val_loss/len(val_loader):.4f} | Val Acc: {100 * correct / total:.2f}%")
    
    #Save the trained weights
    torch.save(model.state_dict(), "steel_defect_model.pth")
    print("Training complete. Model saved")

    # 3. Final Evaluation on Test Set
    model.eval() # Set model to evaluation mode
    correct = 0
    total = 0
    with torch.no_grad(): # No need to track gradients
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print(f"Final Accuracy on Test Set: {100 * correct / total:.2f}%")

if __name__ == "__main__":
    train()