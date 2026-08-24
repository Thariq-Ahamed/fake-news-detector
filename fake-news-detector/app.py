import gradio as gr
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from src.predict import FakeNewsPredictor
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

svm_predictor = None
lstm_predictor = None


def load_models():
    global svm_predictor, lstm_predictor
    try:
        svm_predictor = FakeNewsPredictor(model_type="svm")
        logger.info("SVM model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load SVM model: {e}")

    try:
        lstm_predictor = FakeNewsPredictor(model_type="lstm")
        logger.info("LSTM model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load LSTM model: {e}")


def analyze_news(text, model_choice):
    if not text or len(text.strip()) < 10:
        return "Please enter at least 10 characters.", "", 0

    if model_choice == "SVM" and svm_predictor:
        predictor = svm_predictor
    elif model_choice == "LSTM" and lstm_predictor:
        predictor = lstm_predictor
    else:
        return f"Model '{model_choice}' not loaded. Train it first.", "", 0

    try:
        result = predictor.predict(text)
        logger.info(f"Prediction: {result['label']} ({result['confidence']}%)")

        verdict = f"**{result['label']}** — {result['confidence']}% confidence"
        return verdict, result["cleaned_text"], result["confidence"]
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        return f"Error: {str(e)}", "", 0


with gr.Blocks(theme=gr.themes.Soft(), title="Fake News Detector") as demo:
    gr.Markdown("# Fake News Detection System")
    gr.Markdown("NLP-powered misinformation classifier trained on the LIAR dataset")

    with gr.Row():
        with gr.Column(scale=2):
            text_input = gr.Textbox(
                label="News Statement",
                placeholder="Paste a news headline or statement...",
                lines=5
            )
            model_choice = gr.Radio(
                ["SVM", "LSTM"], value="SVM", label="Model"
            )
            submit_btn = gr.Button("Analyze", variant="primary")

        with gr.Column(scale=1):
            verdict_output = gr.Markdown(label="Verdict")
            confidence_output = gr.Number(label="Confidence Score (%)")
            cleaned_output = gr.Textbox(label="Preprocessed Text", lines=3)

    gr.Examples(
        examples=[
            ["The president signed a new executive order on trade tariffs today."],
            ["Scientists confirm the earth is flat and NASA has been hiding it for decades."],
        ],
        inputs=text_input
    )

    submit_btn.click(
        fn=analyze_news,
        inputs=[text_input, model_choice],
        outputs=[verdict_output, cleaned_output, confidence_output]
    )

if __name__ == "__main__":
    load_models()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
