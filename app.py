
import gradio as gr
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image

# Load trained kidney classification model
MODEL_PATH = "kidney_model.h5"

model = load_model(MODEL_PATH, compile=False)

CLASS_NAMES = ["Cyst", "Normal", "Stone", "Tumor"]

def predict_kidney_disease(image):
    if image is None:
        return "Please upload a CT scan image.", {}

    image = image.convert("RGB")
    image = image.resize((224, 224))

    img_array = np.array(image, dtype=np.float32)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array, verbose=0)[0]

    results = {
        CLASS_NAMES[i]: float(predictions[i])
        for i in range(len(CLASS_NAMES))
    }

    predicted_class = CLASS_NAMES[np.argmax(predictions)]
    confidence = float(np.max(predictions)) * 100

    result_text = (
        f"Predicted Class: {predicted_class}\n"
        f"Confidence: {confidence:.2f}%"
    )

    return result_text, results


demo = gr.Interface(
    fn=predict_kidney_disease,
    inputs=gr.Image(type="pil", label="Upload Kidney CT Image"),
    outputs=[
        gr.Textbox(label="Prediction"),
        gr.Label(label="Class Probabilities")
    ],
    title="Kidney Disease Classification",
    description="AI-based 4-class kidney CT image classification: Cyst, Normal, Stone and Tumor.",
    examples=None
)

if __name__ == "__main__":
    demo.launch()
