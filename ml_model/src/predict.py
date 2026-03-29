import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import load_img, img_to_array
import os

def load_labels(labels_path):
    with open(labels_path, 'r') as f:
        return [line.strip() for line in f.readlines()]

def predict_single_image(model_path, img_path, labels_path):
    if not os.path.exists(img_path):
        print(f"Error: Image '{img_path}' not found.")
        return

    print("Loading model...")
    model = tf.keras.models.load_model(model_path)
    
    print("Loading labels...")
    labels = load_labels(labels_path)

    # Load and preprocess the image
    img = load_img(img_path, target_size=(224, 224))
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) # Add batch dimension
    img_array /= 255.0 # Normalize exactly like we did in training

    print(f"Predicting image: {img_path}...")
    predictions = model.predict(img_array)[0]
    
    # Get top 3 predictions
    top_indices = np.argsort(predictions)[-3:][::-1]
    
    print("\n--- TEST RESULTS ---")
    for i in top_indices:
        print(f"{labels[i]}: {predictions[i] * 100:.2f}%")
        
    print(f"\n---> Most Likely Classification: {labels[top_indices[0]]} <---")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test the Plant Disease Model on a single image')
    parser.add_argument('--image', type=str, required=True, help='Path to the image to test')
    parser.add_argument('--model', type=str, default='final_model.keras', help='Path to the trained model')
    parser.add_argument('--labels', type=str, default='labels.txt', help='Path to labels file')
    args = parser.parse_args()
    
    predict_single_image(args.model, args.image, args.labels)
