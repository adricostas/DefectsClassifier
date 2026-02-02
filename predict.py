import torch
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms
from src.model import get_model
import os
import random


def predict_single_image(image_path, model_path, class_names):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    #1. Preprocessing
    original_img = cv2.imread(image_path)
    gray = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)

    #2. Prepare for Deep Learning model
    input_image = Image.fromarray(enhanced).convert('RGB')

    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    input_tensor = transform(input_image).unsqueeze(0).to(device)

    #3.Inference
    num_classes = len(class_names)
    model = get_model(num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        conf, pred_idx = torch.max(probabilities, 0)
    
    #4.visualization
    label = f"{class_names[pred_idx]}: {conf:.2%}"

    #Draw label on the original image
    cv2.putText(original_img, label, (10,30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
    
    cv2.imshow("Defect prediction", original_img)
    cv2.imwrite("prediction_example.jpg", original_img)
    print(f"Predicted: {label}")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    val_dir = 'data/NEU-DET/validation/images'
    classes = sorted([d for d in os.listdir(val_dir) if os.path.isdir(os.path.join(val_dir, d))])

    #Pick a random image
    random_class = random.choice(classes)
    class_path = os.path.join(val_dir, random_class)
    random_img = random.choice(os.listdir(class_path))

    predict_single_image(os.path.join(class_path, random_img), "steel_defect_model.pth", classes)
