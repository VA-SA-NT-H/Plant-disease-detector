import argparse
import tensorflow as tf

def convert_h5_to_tflite(model_path, tflite_path):
    print(f"Loading model from {model_path}...")
    model = tf.keras.models.load_model(model_path)
    
    print("Converting to TFLite format...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    # Optional: Applying post-training quantization to reduce model size
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    tflite_model = converter.convert()
    
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
        
    print(f"Successfully saved TFLite model to {tflite_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Convert .h5 or .keras model to .tflite')
    parser.add_argument('--model_path', type=str, default='final_model.keras', help='Path to input model')
    parser.add_argument('--output_path', type=str, default='model.tflite', help='Path to output .tflite model')
    args = parser.parse_args()
    
    convert_h5_to_tflite(args.model_path, args.output_path)
