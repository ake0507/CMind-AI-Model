from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "CMind_English_DistilBERT"
MAX_LENGTH = 256
LOW_CONFIDENCE_THRESHOLD = 0.75

CATEGORY_DESCRIPTIONS = {
    "road": "Road damage, potholes, flooding, or blocked roads",
    "water": "Water outages, pipe leaks, or water quality issues",
    "electricity": "Power outages, damaged poles, or exposed wires",
    "waste": "Uncollected waste, overflowing bins, or illegal dumping",
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if not MODEL_DIR.is_dir():
    raise FileNotFoundError(
        f"Model directory not found at {MODEL_DIR}. "
        "Ensure CMind_English_DistilBERT/ is present and Git LFS files are pulled."
    )

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(DEVICE)
model.eval()


def classify_complaint(text: str):
    cleaned = (text or "").strip()
    if not cleaned:
        raise gr.Error("Please enter an English infrastructure complaint description.")

    inputs = tokenizer(
        cleaned,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].cpu()

    scores = {
        model.config.id2label[i]: float(probs[i].item())
        for i in range(model.config.num_labels)
    }

    best_id = int(torch.argmax(probs).item())
    best_label = model.config.id2label[best_id]
    best_conf = float(probs[best_id].item())
    description = CATEGORY_DESCRIPTIONS.get(best_label, "")

    summary = (
        f"### Predicted Category: `{best_label.upper()}`\n"
        f"**Confidence:** {best_conf * 100:.2f}%  \n"
        f"**Scope:** {description}"
    )
    if best_conf < LOW_CONFIDENCE_THRESHOLD:
        summary += (
            "\n\n> **Review Recommended:** Confidence is below "
            f"{int(LOW_CONFIDENCE_THRESHOLD * 100)}%. "
            "Please verify this complaint manually."
        )

    return summary, scores


EXAMPLES = [
    ["A large pothole has formed on the main road near the bus station."],
    ["There is no running water in our neighborhood since yesterday."],
    ["Several houses are experiencing a power outage after the storm."],
    ["Household rubbish has not been collected for two weeks."],
    ["A broken power pole is leaning dangerously beside the road."],
    ["Construction materials are blocking half of the road."],
]

with gr.Blocks(title="CMind — Infrastructure Complaint Classifier") as demo:
    gr.Markdown(
        "# CMind — English Infrastructure Complaint Classifier\n"
        "Test the fine-tuned **DistilBERT** model (`CMind_English_DistilBERT`) on English "
        "citizen complaints across four categories: `road`, `water`, `electricity`, and `waste`.\n\n"
        f"*Running on: `{DEVICE.type.upper()}` · Max length: `{MAX_LENGTH}` tokens*"
    )

    with gr.Row():
        with gr.Column(scale=2):
            complaint_input = gr.Textbox(
                label="Complaint Description (English)",
                placeholder="Enter a citizen complaint, e.g. 'There is a broken water pipe flooding the street.'",
                lines=4,
            )
            with gr.Row():
                classify_btn = gr.Button("Classify Complaint", variant="primary")
                clear_btn = gr.Button("Clear")

        with gr.Column(scale=2):
            summary_output = gr.Markdown(label="Prediction Summary")
            scores_output = gr.Label(
                label="Category Confidence Scores",
                num_top_classes=4,
            )

    gr.Examples(
        examples=EXAMPLES,
        inputs=complaint_input,
        outputs=[summary_output, scores_output],
        fn=classify_complaint,
        run_on_click=True,
        cache_examples=False,
    )

    gr.Markdown(
        "---\n"
        "**Note:** This is an English-only baseline model. Confidence scores are softmax "
        "output probabilities, not guarantees of accuracy—staff should verify uncertain or "
        "ambiguous predictions."
    )

    classify_btn.click(
        fn=classify_complaint,
        inputs=complaint_input,
        outputs=[summary_output, scores_output],
    )
    complaint_input.submit(
        fn=classify_complaint,
        inputs=complaint_input,
        outputs=[summary_output, scores_output],
    )
    clear_btn.click(
        fn=lambda: ("", "", None),
        inputs=None,
        outputs=[complaint_input, summary_output, scores_output],
    )


if __name__ == "__main__":
    demo.launch()
