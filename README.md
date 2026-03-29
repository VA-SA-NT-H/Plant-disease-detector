# Plant Disease Detector & Severity Predictor

## 1. Objective of the Project
The main objective is to develop a smart, offline-capable agricultural assistant that:
- Identifies crop diseases accurately
- Predicts how the disease will progress
- Helps farmers take preventive actions early

## 2. Core Idea
The system uses a trained Convolutional Neural Network (CNN) to analyze images of plant leaves and classify them into categories such as:
- Healthy
- Early-stage disease
- Severe disease

Additionally, a severity prediction module estimates how the disease may evolve over time.

## 3. System Architecture
```mermaid
flowchart TD
    A[Input: Leaf Image via Web Browser] --> B[Web Dashboard: Drag and Drop UI]
    B -->|HTTP POST| C[FastAPI Python Server]
    C --> D[Image Preprocessing: Resize, Normalize]
    D --> E[ML Model: MobileNetV2 .keras]
    E --> F[Severity Prediction & Classification]
    F -->|JSON Response| G[Result Display + Treatment Suggestion]
```

## 4. Working Principle
- **Step 1: Image Acquisition:** User drags and drops a leaf image into the Web browser dashboard.
- **Step 2: Server Upload:** Image is sent securely to the FastAPI Python backend.
- **Step 3: Image Preprocessing:** Server resizes image (224x224), normalizes pixel values safely.
- **Step 4: Disease Detection (ML Model):** Processed image is passed via TensorFlow/Keras to extract features and output disease subclass in less than 200ms.
- **Step 4: Severity Prediction:** Predicts whether the disease is early or severe and how fast it may spread using classification-based severity labels or a regression model.
- **Step 5: Result Generation:** Displays disease name, severity level, and suggested treatment.

## 5. Machine Learning Techniques
- **CNNs:** For image classification and feature extraction.
- **Transfer Learning:** Using pre-trained models like MobileNet for better accuracy with less data.
- **TensorFlow Lite:** Converts the model into a lightweight version for offline mobile execution.

## 6. Technology Stack
- **Backend Server:** Python, FastAPI, Uvicorn
- **Frontend UI:** Modern HTML5, Vanilla JavaScript, Glassmorphism CSS3
- **Libraries:** TensorFlow, Keras, Pillow, OpenCV

## 7. Key Features
- **Offline Functionality:** No internet required. Works directly on mobile device.
- **Real-Time Detection:** Instant results after capturing image.
- **Severity Prediction:** Predicts disease progression.
- **User-Friendly Interface:** Simple mobile app for farmers.
- **Scalable Design:** Can be extended to multiple crops.

## 8. Real-World Applications
- Rural farming assistance
- Smart agriculture systems
- Government agricultural schemes
- Precision farming

## 9. Challenges and Limitations
- Variations in lighting conditions
- Limited dataset for some crops
- Model size constraints for mobile devices
- Accuracy depends on image quality

## 10. Future Enhancements
- Multi-language support (Tamil, Hindi, etc.)
- Voice-based guidance for farmers
- Weather-based disease prediction
- Integration with IoT sensors
- Cloud sync (optional when internet available)
