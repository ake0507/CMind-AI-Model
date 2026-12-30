# CMind AI Model — English Infrastructure Complaint Classification

Fine-tuned **DistilBERT** (`distilbert-base-uncased`) multi-class text classification model for **CMind**, an AI-powered public infrastructure intelligence platform. The model reads an English citizen complaint description and classifies it into one of four infrastructure service categories: `road`, `water`, `electricity`, or `waste`.

> **Academic Context:** Senior project artifact developed at **Adama Science and Technology University** (College of Electrical Engineering and Computing, Department of Software Engineering).

---

## Classification Categories

The label mapping below matches [`CMind_English_DistilBERT/config.json`](CMind_English_DistilBERT/config.json):

| Label ID | Category | Scope | Example Complaint |
| :---: | :--- | :--- | :--- |
| `0` | `road` | Potholes, damaged roads, flooding, blocked roads, accessibility issues | *"A large pothole is blocking traffic."* |
| `1` | `water` | Water outages, pipe leaks, contaminated water, supply/quality issues | *"There is no running water in our neighborhood."* |
| `2` | `electricity` | Power outages, damaged poles, exposed wires, electrical supply issues | *"Several houses are experiencing a power outage."* |
| `3` | `waste` | Uncollected waste, overflowing containers, illegal dumping, disposal issues | *"Household rubbish has not been collected."* |

---

## Repository Structure

```text
CMind-AI-Model/
├── .gitattributes                         # Git LFS tracking for *.safetensors and *.bin
├── app.py                                 # Gradio web UI to test the model interactively
├── README.md                              # Project documentation
├── requirements.txt                       # Python dependencies (inference, UI, and training)
├── dataset/
│   └── CMind_English_Dataset.csv          # 4,000-row synthetic English complaint dataset
├── notebooks/
│   └── CMind_Training.ipynb               # DistilBERT training & evaluation notebook (Colab)
└── CMind_English_DistilBERT/              # Saved model & tokenizer artifacts
    ├── config.json                        # Model architecture and id2label/label2id config
    ├── model.safetensors                  # Model weights (~255 MB / 267,838,720 bytes, Git LFS)
    ├── tokenizer.json                     # Fast tokenizer definition and vocabulary (~711 KB)
    ├── tokenizer_config.json              # Tokenizer configuration (uncased BertTokenizer)
    └── training_args.bin                  # Saved Hugging Face TrainingArguments (~5.3 KB, Git LFS)
```

> **Note:** Large binary files (`*.safetensors`, `*.bin`) are stored with **Git LFS**. Because the model was saved with `transformers` `5.27.1`, tokenizer assets are stored in `tokenizer.json` and `tokenizer_config.json` rather than separate `vocab.txt` / `special_tokens_map.json` files.

---

## Quick Start

### 1. Clone the Repository (with Git LFS)

Make sure [Git LFS](https://git-lfs.com/) is installed so the model weights are downloaded instead of pointer files:

```bash
git lfs install
git clone https://github.com/ake0507/CMind-AI-Model.git
cd CMind-AI-Model
```

If you already cloned the repository without Git LFS:

```bash
git lfs pull
```

### 2. Install Dependencies

For inference and the Gradio UI:

```bash
python -m pip install torch "transformers>=5.27.1" safetensors gradio
```

Or install everything (including training & evaluation notebook packages):

```bash
python -m pip install -r requirements.txt
```

> The saved configuration reports `transformers_version: "5.27.1"`.

### 3. Test with the Gradio Web UI

```bash
python app.py
```

Open the local URL printed in the terminal (by default `http://127.0.0.1:7860`) to enter complaints, view all four class confidence scores, and click built-in examples.

### 4. Run Inference in Python

> In the project report, the model was originally saved to `/content/CMind_Trained_Model` in Google Colab. In this repository, it is stored at `./CMind_English_DistilBERT`.

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model_dir = "./CMind_English_DistilBERT"

tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForSequenceClassification.from_pretrained(model_dir)
model.eval()


def classify_complaint(text: str) -> dict:
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=256,
    )
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]

    pred_id = int(torch.argmax(probs).item())
    return {
        "category": model.config.id2label[pred_id],
        "confidence": float(probs[pred_id].item()),
        "scores": {
            model.config.id2label[i]: round(float(probs[i].item()), 4)
            for i in range(model.config.num_labels)
        },
    }


print(classify_complaint("There is no water supply in our neighborhood."))
```

### 5. Planned CMind Integration Workflow

1. A citizen submits a complaint through the CMind platform.
2. The backend receives the English complaint text.
3. The tokenizer converts the text into token IDs and attention masks.
4. `DistilBertForSequenceClassification` predicts the category and confidence scores.
5. The complaint, predicted category, and confidence are stored in the application database.
6. The category is displayed on the CMind dashboard for staff review and management.

> Confidence values are softmax output probabilities, not guarantees of correctness. Staff should verify predictions, especially for ambiguous or low-confidence complaints.

---

## Model Architecture & Training Configuration

### Architecture (from `config.json` & `tokenizer_config.json`)

| Property | Value |
| :--- | :--- |
| Base checkpoint | `distilbert-base-uncased` |
| Architecture | `DistilBertForSequenceClassification` |
| Problem type | `single_label_classification` (4 classes) |
| Language | English (uncased, `do_lower_case: true`) |
| Hidden size / FFN size | `768` / `3072` |
| Transformer layers / heads | `6` / `12` |
| Activation | `gelu` |
| Dropout / Attention / Classifier | `0.1` / `0.1` / `0.2` |
| Vocabulary size | `30522` |
| Max position embeddings / tokenizer max | `512` (`256` used during training per specification) |
| Saved weight dtype | `float32` |
| Transformers version | `5.27.1` |

### Training Settings (verified against `training_args.bin` & documentation)

| Setting | Value |
| :--- | :--- |
| Environment | Google Colab (single CUDA GPU, `_n_gpu: 1`) |
| Training / Evaluation batch size | `8` / `8` |
| Epochs | `3` |
| Reported training steps | `1,050` |
| Learning rate | `2e-5` (`0.00002`), linear scheduler, `warmup_steps: 0` |
| Optimizer | `adamw_torch_fused` (`beta1=0.9`, `beta2=0.999`, `eps=1e-8`) |
| Weight decay | `0.01` |
| Mixed precision | `fp16: True` |
| Evaluation / Save strategy | `epoch` / `epoch` (`save_steps: 500`) |
| Best checkpoint selection | `weighted_f1` (`load_best_model_at_end: True`, `greater_is_better: True`) |
| Random seed | `42` |
| Original output directory | `./cmind_english_results` |
| Train / Validation / Test split (spec) | Group-aware 70% / 15% / 15% (`GroupShuffleSplit`, seed `42`) |

---

## Dataset Documentation

Two project reports describe both the **planned collection target** and the **datasets actually inspected/prepared during development**. These must be kept distinct:

### A. Planned Real-Data Specification (Dataset Plan, Nov 18, 2026)

- **Target size:** 4,000 genuine English citizen reports (1,000 per category) — *defined as a collection target, not an existing collected dataset*.
- **Planned sources:** Interviews with pilot-city residents, community questionnaires, CMind prototype submissions, and interviews with municipal/utility staff (with permission, consent, and PII removal).
- **CSV Schema (UTF-8):**

| Column | Description | Requirement |
| :--- | :--- | :--- |
| `report_id` | Unique report identifier | Recommended |
| `text` | Original English complaint text | Required |
| `language` | `en` (or `english`) | Required |
| `category` | `road`, `water`, `electricity`, or `waste` | Required |
| `incident_group` | Shared ID for reports describing the same incident (otherwise blank) | Recommended |

- **Automated notebook cleaning:** Trims whitespace, removes empty rows, lowercases `language` and `category`, filters to English rows and valid categories, and assigns a unique group ID when `incident_group` is blank.
- **Splitting policy:** Group-aware 70/15/15 `GroupShuffleSplit` (`seed=42`) to keep reports from the same incident in the same split (approx. 2,800 train / 600 val / 600 test; grouped but not stratified).

### B. Datasets Examined in Development (Evaluation Report, Dec 22, 2026)

The inspected 2,800-record files had 9 columns: `report_id`, `text`, `language`, `category`, `incident_group`, `source`, `verified`, `location`, and `priority`.

1. **Initial 2,800-record dataset (severe duplication found):**
   - **2,718 repeated text occurrences (~97.07%)** and only **82 unique descriptions**:

   | Category | Total Records | Unique Texts | Duplicate Occurrences |
   | :--- | :---: | :---: | :---: |
   | Electricity | 714 | 25 | 689 |
   | Road | 683 | 15 | 668 |
   | Waste | 717 | 10 | 707 |
   | Water | 686 | 32 | 654 |
   | **Total** | **2,800** | **82** | **2,718** |

2. **Improved 2,800-record dataset:**
   - Shape `2,800 × 9`, **0 duplicate texts**, **2,800 unique descriptions** (Electricity: `685`, Road: `693`, Waste: `706`, Water: `716`).
   - `location` and `priority` had `2,800` missing values (not used for 4-category text classification).
   - Uniqueness alone does not prove independent collection or semantic diversity; source verification and content inspection remain necessary.

3. **Separate 4,000-record synthetic dataset:**
   - Balanced template-based synthetic English descriptions: **1,000 per category** (`road`, `water`, `electricity`, `waste`).
   - **Important:** This dataset is **synthetic** and must **not** be reported as 4,000 real Ethiopian citizen complaints. Template-generated text can produce overly optimistic evaluation metrics.

---

## Experimental Results

Per the technical report, each evaluation below comes from a **different procedure** and should be interpreted separately:

### 1. Reported Training & Validation Run

| Metric | Reported Value |
| :--- | :---: |
| Training epochs | 3 |
| Training steps | 1,050 |
| Training loss | 0.0428 |
| Validation loss | 0.000783 |
| Validation accuracy / precision / recall / F1 | 100% |

> Because the initial dataset contained extensive repeated descriptions, a 100% validation score is **not** sufficient evidence of real-world generalization.

### 2. Earlier Held-Out Test Split (600 Records)

| Category | Test Records | Precision | Recall | F1-score |
| :--- | :---: | :---: | :---: | :---: |
| Road | 161 | 1.00 | 1.00 | 1.00 |
| Water | 158 | 1.00 | 1.00 | 1.00 |
| Electricity | 137 | 1.00 | 1.00 | 1.00 |
| Waste | 144 | 1.00 | 1.00 | 1.00 |
| **Total / Overall** | **600** | — | — | **100% accuracy** |

> **Data Leakage Warning:** Repeated descriptions in the initial dataset could appear across both training and test splits when split randomly. Treat this strictly as an earlier experimental result, not confirmed real-world accuracy.

### 3. Manual Complaint Evaluation (40 Examples)

Evaluated on 40 manually written English complaints (10 per category):

| Category | Examples | Correct | Accuracy |
| :--- | :---: | :---: | :---: |
| Road | 10 | 9 | 90% |
| Water | 10 | 10 | 100% |
| Electricity | 10 | 10 | 100% |
| Waste | 10 | 9 | 90% |
| **Total** | **40** | **38** | **95%** |

Notable cases:
- **Misclassification (`road`):** *"Construction materials are blocking half of the road."* → predicted `waste` (confidence: `78.05%`), expected `road`.
- **Lower-confidence correct (`electricity`):** *"A broken power pole is leaning dangerously beside the road."* → predicted `electricity` (confidence: `71.51%`).

> Treat the 95% score as an **initial functional assessment**, not a definitive independent benchmark.

### 4. Earlier Small-Dataset Baseline (16 Reports)

- Split: 11 train / 2 validation / 3 test
- Test accuracy, weighted precision, weighted recall, and weighted F1: **33.33%**

---

## Limitations & Research Notes

1. **English-only baseline:** Trained and evaluated only on English text; non-English complaints are out of scope.
2. **Dataset provenance & duplication:** Real vs. synthetic records must be explicitly separated. The 4,000-record dataset is synthetic/template-based, and the initial 2,800-record dataset had ~97.07% duplicate text occurrences.
3. **Evaluation validity:** Neither the earlier 100% test metrics (potential duplicate leakage) nor the 40-example manual evaluation (small sample size) establishes reliable real-world generalization.
4. **Ambiguous/multi-category reports:** Examples like construction materials blocking a road or damaged poles beside a road can overlap between categories and may require clearer labeling rules or human review.
5. **Recommended next steps:**
   - Collect and human-verify more independently written real-world English citizen complaints.
   - Keep real and synthetic records clearly labeled and separated (never mix synthetic rows into the held-out test set).
   - Apply duplicate and near-duplicate detection before splitting.
   - Enforce group-aware train/validation/test splits using `incident_group`.
   - Evaluate on a larger independent test set using per-class metrics, confusion matrices, and confidence calibration.
   - Add difficult/ambiguous examples and monitor live prediction quality after CMind integration.

---

## Source Documents & Author

This README consolidates the saved model artifacts in [`CMind_English_DistilBERT/`](CMind_English_DistilBERT/) and the following senior project reports:

1. *The Dataset for the AI Feature in Our Senior Project* (11/18/2026) — dataset plan, CSV schema, cleaning rules, and baseline training setup.
2. *AI Model for Public Infrastructure Complaint Classification Report* (12/22/2026) — dataset inspection, model development, experimental results, limitations, and research notes.

- **Author:** Aklilu Desalegn (`UGR/30121/15`)
- **Advisor:** Mr. Wendirad Demelash Tiku
- **Institution:** Adama Science and Technology University — Department of Software Engineering
