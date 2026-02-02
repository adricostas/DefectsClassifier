import cv2
import numpy as np

import cv2
import os
import random
import matplotlib.pyplot as plt

def visualize_clahe_comparison(dataset_path, output_name="comparativa_preprocesamiento.png", num_images=5):
    # 1. Obtener lista de todas las imágenes (buscando en subcarpetas)
    all_image_paths = []
    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            if file.endswith(('.jpg', '.png', '.jpeg', '.bmp')):
                all_image_paths.append(os.path.join(root, file))
    
    if not all_image_paths:
        print("No se encontraron imágenes. Revisa la ruta del dataset.")
        return

    # 2. Seleccionar imágenes aleatorias
    selected_paths = random.sample(all_image_paths, min(num_images, len(all_image_paths)))
    
    # 3. Configurar la visualización de Matplotlib
    fig, axes = plt.subplots(num_images, 2, figsize=(10, 3 * num_images))
    plt.subplots_adjust(hspace=0.4)
    
    # Configurar el objeto CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    for i, img_path in enumerate(selected_paths):
        # Leer imagen en escala de grises
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        
        # Aplicar CLAHE
        img_clahe = clahe.apply(img)
        
        # Obtener nombre de la clase (nombre de la carpeta padre)
        class_name = os.path.basename(os.path.dirname(img_path))
        
        # Mostrar Original
        axes[i, 0].imshow(img, cmap='gray')
        axes[i, 0].set_title(f"Original: {class_name}")
        axes[i, 0].axis('off')
        
        # Mostrar con CLAHE
        axes[i, 1].imshow(img_clahe, cmap='gray')
        axes[i, 1].set_title(f"Con CLAHE (Realzado)")
        axes[i, 1].axis('off')

    plt.tight_layout()
  
    plt.savefig(output_name, dpi=300) 
    print(f"Figure successfully saved: {output_name}")
    
    plt.show()

PATH_DATASET = 'data/NEU-DET/train/images' 
visualize_clahe_comparison(PATH_DATASET, output_name="analisis_neu_clahe.png")