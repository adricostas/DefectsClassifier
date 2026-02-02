import cv2
from torch.utils.data import Dataset
from PIL import Image 
import os

class NEUDataset(Dataset):
    def __init__(self, root_dir, transform = None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []
        
        # Filter: Only list actual directories, ignoring hidden files like .DS_Store
        classes = [d for d in sorted(os.listdir(root_dir)) 
                   if os.path.isdir(os.path.join(root_dir, d)) and not d.startswith('.')]
        
        self.class_to_idx = {cls: i for i, cls in enumerate(classes)}
        
        print(f"Found classes: {self.class_to_idx}") # Debug helper

        for class_name in self.class_to_idx:
            class_path = os.path.join(root_dir, class_name)
            for img_name in os.listdir(class_path):
                # Only collect common image formats
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    self.image_paths.append(os.path.join(class_path, img_name))
                    self.labels.append(self.class_to_idx[class_name])
    

    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        #Load image with OpenCV
        img_path = self.image_paths[idx]
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        #Apply CLAHE filter
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        image = clahe.apply(image)

        #Convert to PIL
        image = Image.fromarray(image).convert('RGB')

        if self.transform:
            image = self.transform(image)
        
        label = self.labels[idx]
        
        return image, label