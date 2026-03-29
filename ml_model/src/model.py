import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model

def create_model(num_classes, img_size=(224, 224, 3)):
    """
    Creates a MobileNetV2 based model for disease classification.
    """
    base_model = MobileNetV2(
        input_shape=img_size, 
        include_top=False, 
        weights='imagenet'
    )
    
    # Freeze the base model layers initially
    base_model.trainable = False
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.2)(x)
    
    # We can have a combined dense layer predicting 'classes'
    # E.g. (Tomato_Early_Blight, Tomato_Healthy, Potato_Late_Blight...)
    predictions = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model
