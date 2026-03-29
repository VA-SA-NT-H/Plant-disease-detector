import os
import cv2
import numpy as np

def create_dummy_images(base_dir, classes, num_images=10, size=(224, 224, 3)):
    for cls in classes:
        cls_dir = os.path.join(base_dir, cls)
        os.makedirs(cls_dir, exist_ok=True)
        print(f"Generating images for {cls} in {cls_dir}")
        for i in range(num_images):
            # Create a random noisy image
            img = np.random.randint(0, 255, size, dtype=np.uint8)
            # Add some color bias to distinguish classes a bit
            if cls == 'Healthy':
                img[:, :, 1] = np.clip(int(img.mean()) + 50, 0, 255) # More green
            else:
                img[:, :, 2] = np.clip(int(img.mean()) + 50, 0, 255) # More red/brown

            cv2.imwrite(os.path.join(cls_dir, f"{cls}_{i}.jpg"), img)

if __name__ == '__main__':
    classes = ['Healthy', 'Early_Blight', 'Late_Blight']
    # The data_loader.py uses validation_split=0.2, so we just drop everything in 'dataset'
    create_dummy_images("dataset", classes, num_images=30)
    print("Dummy dataset created at 'dataset'.")
