import os
import argparse
from data_loader import get_data_generators
from model import create_model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import matplotlib.pyplot as plt

def plot_history(history, save_path):
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='train_acc')
    plt.plot(history.history['val_accuracy'], label='val_acc')
    plt.title('Accuracy')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='train_loss')
    plt.plot(history.history['val_loss'], label='val_loss')
    plt.title('Loss')
    plt.legend()
    
    plt.savefig(save_path)
    print(f"Saved training history plot to {save_path}")

def main(args):
    dataset_dir = args.dataset_dir
    epochs = args.epochs
    batch_size = args.batch_size
    
    if not os.path.exists(dataset_dir):
        print(f"Error: Dataset directory '{dataset_dir}' not found.")
        return
        
    train_gen, val_gen = get_data_generators(dataset_dir, batch_size=batch_size)
    
    num_classes = len(train_gen.class_indices)
    print(f"Found {num_classes} classes: {train_gen.class_indices}")
    
    model = create_model(num_classes)
    
    checkpoint_path = "best_model.h5"
    callbacks = [
        ModelCheckpoint(checkpoint_path, monitor='val_accuracy', save_best_only=True, verbose=1),
        EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)
    ]
    
    print("Starting training...")
    history = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=callbacks
    )
    
    plot_history(history, "training_history.png")
    
    # Force save the final model
    model.save("final_model.keras")
    print("Saved final_model.keras")
    
    # Save a mapping of labels
    with open("labels.txt", "w") as f:
        for cls_name, idx in sorted(train_gen.class_indices.items(), key=lambda x: x[1]):
            f.write(f"{cls_name}\n")
    print("Saved labels.txt")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Plant Disease Model')
    parser.add_argument('--dataset_dir', type=str, required=True, help='Path to the dataset directory')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs to train')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    args = parser.parse_args()
    
    main(args)
