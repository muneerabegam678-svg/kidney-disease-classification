
import os
import pickle
import numpy as np
import tensorflow as tf
import faiss
import streamlit as st

from PIL import Image
from groq import Groq
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer

from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)
from reportlab.lib.styles import getSampleStyleSheet


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

REPO_ID = "MuneeraBegam/kidney-disease-classification"
MODEL_FILE = "kidney_model.h5"

CLASS_NAMES = ["Cyst", "Normal", "Stone", "Tumor"]

RAG_FOLDER = "rag-kidneycare"

INDEX_PATH = os.path.join(
    RAG_FOLDER,
    "kidneycare_faiss.index"
)

CHUNKS_PATH = os.path.join(
    RAG_FOLDER,
    "kidneycare_chunks.pkl"
)


# ==========================================
# 2. LOAD KIDNEY CLASSIFICATION MODEL
# ==========================================

@st.cache_resource
def load_kidney_model():

    model_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=MODEL_FILE
    )

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    return model


# ==========================================
# 3. KIDNEY IMAGE PREDICTION
# ==========================================

def predict_kidney_image(image, model):

    image = image.convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(
        image,
        dtype=np.float32
    ) / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    predictions = model.predict(
        image_array,
        verbose=0
    )[0]

    if len(predictions) != len(CLASS_NAMES):
        raise ValueError(
            "Model output does not match expected classes."
        )

    predicted_index = int(np.argmax(predictions))

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = float(
        predictions[predicted_index]
    ) * 100

    scores = {
        name: float(score) * 100
        for name, score in zip(
            CLASS_NAMES,
            predictions
        )
    }

    return predicted_class, confidence, scores


# ==========================================
# 4. LOAD RAG KNOWLEDGE BASE
# ==========================================

@st.cache_resource
def load_rag_resources():

    if not os.path.exists(INDEX_PATH):
        raise FileNotFoundError(
            f"FAISS index not found: {INDEX_PATH}"
        )

    if not os.path.exists(CHUNKS_PATH):
        raise FileNotFoundError(
            f"Chunks file not found: {CHUNKS_PATH}"
        )

    index = faiss.read_index(INDEX_PATH)

    with open(CHUNKS_PATH, "rb") as file:
        chunks = pickle.load(file)

    if isinstance(chunks, dict):
        chunks = chunks.get(
            "chunks",
            chunks.get("texts", [])
        )

    if len(chunks) != index.ntotal:
        raise ValueError(
            "Number of chunks does not match FAISS index."
        )

    encoder = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    return index, chunks, encoder


# ==========================================
# 5. RETRIEVE RELEVANT INFORMATION
# ==========================================

def retrieve_context(
    question,
    index,
    chunks,
    encoder,
    top_k=3
):

    query_embedding = encoder.encode(
        [question],
        normalize_embeddings=True
    ).astype("float32")

    k = min(top_k, index.ntotal)

    if k == 0:
        return ""

    scores, indices = index.search(
        query_embedding,
        k
    )

    results = []

    for idx in indices[0]:

        if 0 <= idx < len(chunks):
            results.append(str(chunks[idx]))

    return "\n\n".join(results)


# ==========================================
# 6. GROQ API CONNECTION
# ==========================================

def get_groq_client():

    api_key = st.secrets.get(
        "GROQ_API_KEY",
        os.getenv("GROQ_API_KEY")
    )

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not configured."
        )

    return Groq(api_key=api_key)


# ==========================================
# 7. GROQ + RAG CHATBOT
# ==========================================

def ask_kidney_ai(
    question,
    index,
    chunks,
    encoder,
    language="English"
):

    context = retrieve_context(
        question,
        index,
        chunks,
        encoder
    )

    if not context.strip():
        return (
            "The uploaded medical knowledge document "
            "does not contain enough information to answer."
        )

    client = get_groq_client()

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are KidneyCare AI, an educational "
                    "kidney health assistant. Answer using "
                    "only the supplied document context. "
                    "If information is missing, say so. "
                    "Do not diagnose or prescribe medicines. "
                    f"Reply in {language}."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Knowledge base:\n{context}\n\n"
                    f"Question:\n{question}"
                )
            }
        ],
        temperature=0.2
    )

    return response.choices[0].message.content


# ==========================================
# 8. GENERATE PDF MEDICAL REPORT
# ==========================================

def generate_kidney_report(
    predicted_class,
    confidence,
    scores
):

    file_path = "KidneyCare_AI_Report.pdf"

    document = SimpleDocTemplate(
        file_path,
        pagesize=A4
    )

    styles = getSampleStyleSheet()

    story = []

    story.append(
        Paragraph(
            "KidneyCare AI - Image Analysis Report",
            styles["Title"]
        )
    )

    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            f"Predicted Class: {predicted_class}",
            styles["Heading2"]
        )
    )

    story.append(
        Paragraph(
            f"Model Confidence: {confidence:.2f}%",
            styles["BodyText"]
        )
    )

    story.append(Spacer(1, 15))

    story.append(
        Paragraph(
            "Class Scores",
            styles["Heading2"]
        )
    )

    for name, score in scores.items():

        story.append(
            Paragraph(
                f"{name}: {score:.2f}%",
                styles["BodyText"]
            )
        )

    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "Important: This is an educational AI model "
            "prediction, not a confirmed medical diagnosis. "
            "Please consult a qualified healthcare professional.",
            styles["BodyText"]
        )
    )

    document.build(story)

    return file_path
