import streamlit as st
from PIL import Image, ImageDraw
import torch
from transformers import (
    AutoProcessor, BlipForQuestionAnswering,
    DetrImageProcessor, DetrForObjectDetection,
    AutoTokenizer, GPT2LMHeadModel
)
import requests
import os

st.set_page_config(page_title="Explainable VQA", layout="wide")

TRAINED_MODEL_PATH = "my-vqa-model"

DETR_MODEL_NAME = "facebook/detr-resnet-50"
RATIONALE_MODEL_NAME = "gpt2"

DETR_THRESHOLD = 0.8

@st.cache_resource
def load_models():
    """Loads all models into memory."""
    print("Loading models...")

    if not os.path.exists(TRAINED_MODEL_PATH):
        st.error(f"Error: Model directory '{TRAINED_MODEL_PATH}' not found.")
        st.error("Please run 'train.py' first to train and save your VQA model.")
        return None, None, None, None, None, None

    try:
        vqa_processor = AutoProcessor.from_pretrained(TRAINED_MODEL_PATH)
        vqa_model = BlipForQuestionAnswering.from_pretrained(TRAINED_MODEL_PATH)
        print("VQA model loaded successfully.")

        detr_processor = DetrImageProcessor.from_pretrained(DETR_MODEL_NAME)
        detr_model = DetrForObjectDetection.from_pretrained(DETR_MODEL_NAME)
        print("DETR model loaded successfully.")

        rationale_tokenizer = AutoTokenizer.from_pretrained(RATIONALE_MODEL_NAME)
        rationale_model = GPT2LMHeadModel.from_pretrained(RATIONALE_MODEL_NAME)
        if rationale_tokenizer.pad_token is None:
            rationale_tokenizer.pad_token = rationale_tokenizer.eos_token
            rationale_model.config.pad_token_id = rationale_model.config.eos_token_id
        print("Rationale (GPT-2) model loaded successfully.")

        return vqa_processor, vqa_model, detr_processor, detr_model, rationale_tokenizer, rationale_model

    except Exception as e:
        st.error(f"An error occurred while loading models: {e}")
        return None, None, None, None, None, None


def get_vqa_answer(image, question, processor, model):
    """Gets the answer from the VQA model."""
    inputs = processor(images=image, text=question, return_tensors="pt")
    generated_ids = model.generate(**inputs, max_new_tokens=20)
    answer = processor.decode(generated_ids[0], skip_special_tokens=True)
    return answer.strip()

def get_textual_rationale(question, answer, detected_labels, tokenizer, model):
    """Generates a textual rationale using GPT-2, with object context."""

    if detected_labels:
        labels_str = ", ".join(detected_labels)
        context = f"Based on visual evidence of a {labels_str}"
    else:
        context = "Based on the image"

    prompt = f"{context}, provide a simple visual description of the {answer}."

    inputs = tokenizer(prompt, return_tensors="pt")
    output_ids = model.generate(
        **inputs,
        max_length=len(inputs['input_ids'][0]) + 40,
        num_return_sequences=1,
        no_repeat_ngram_size=2,
        pad_token_id=tokenizer.pad_token_id,
        top_k=50,
        top_p=0.95,
        early_stopping=True
    )

    full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    rationale = full_text.split(prompt)[-1].strip()

    if "." in rationale:
        rationale = (rationale.split('.')[0] + '.').strip()
    else:
        rationale = rationale + "."

    return rationale

def get_visual_explanation(image, processor, model, id2label):
    """
    Gets visual explanation (bounding boxes) using DETR.
    Returns the image with boxes drawn and a list of detected labels.
    """
    inputs = processor(images=image, return_tensors="pt")
    outputs = model(**inputs)

    target_sizes = torch.tensor([image.size[::-1]])
    results = processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=DETR_THRESHOLD)[0]

    annotated_image = image.copy()
    draw = ImageDraw.Draw(annotated_image)
    detected_labels = []

    for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
        label_name = id2label.get(label.item(), "unknown")
        detected_labels.append(label_name)

        box = [round(i, 2) for i in box.tolist()]
        draw.rectangle(box, outline="red", width=3)
        draw.text((box[0], box[1]), f"{label_name}", fill="red")

    return annotated_image, list(set(detected_labels))

vqa_processor, vqa_model, detr_processor, detr_model, rationale_tokenizer, rationale_model = load_models()

st.title("🤖 Explainable Visual Question Answering (VQA)")
st.subheader("This app answers your questions about an image and *explains* its reasoning.")

if vqa_processor is None:
    st.stop()

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    raw_image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(raw_image, caption="Uploaded Image", use_container_width=True)
        question = st.text_input("Ask a question about the image:")

    with col2:
        if st.button("Get Answer and Explanation", type="primary"):
            if not question:
                st.warning("Please enter a question.")
            else:
                st.subheader("💡 Answer")
                with st.spinner("Thinking..."):
                    answer = get_vqa_answer(raw_image, question, vqa_processor, vqa_model)
                    st.success(f"**Answer:** {answer}")

                st.subheader("🖼️ Visual Explanation (Object Detection)")
                with st.spinner("Analyzing image regions..."):
                    annotated_image, labels = get_visual_explanation(
                        raw_image,
                        detr_processor,
                        detr_model,
                        detr_model.config.id2label
                    )
                    st.image(annotated_image, caption="Relevant image regions", use_container_width=True)
                    st.markdown(f"**Detected Objects:** `{'`, `'.join(labels)}`")

                st.subheader("💬 Textual Explanation (Rationale)")
                with st.spinner("Generating rationale..."):
                    rationale = get_textual_rationale(question, answer, labels, rationale_tokenizer, rationale_model)
                    st.info(f"**Because:** {rationale}")

else:
    st.info("Please upload an image to get started.")