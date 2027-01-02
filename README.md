# CMind AI Model — English Infrastructure Complaint Classification

Fine-tuned **DistilBERT** (`distilbert-base-uncased`) multi-class text classification model for **CMind**, an AI-powered public infrastructure intelligence platform. The model reads an English citizen complaint description and classifies it into one of four infrastructure service categories: `road`, `water`, `electricity`, or `waste`.

The repository also includes a **4,000-row template-grouped synthetic English dataset**, a **model comparison training notebook** (TF-IDF + Logistic Regression, TF-IDF + Linear SVM, and DistilBERT), and a **Gradio web UI** for interactive testing.

> **Academic Context:** Senior project artifact developed at **Adama Science and Technology University** (College of Electrical Engineering and Computing, Department of Software Engineering).

---

## Classification Categories

The label mapping below matches [`CMind_English_DistilBERT/config.json`](CMind_English_DistilBERT/config.json):

| Label ID | Category | Scope | Example Complaint |
| :---: | :--- | :--- | :--- |
| `0` | `road` | Potholes, damaged roads, drainage/flooding, blocked roads, accessibility issues | *"A large pothole is blocking traffic."* |
| `1` | `water` | Water outages, pipe leaks, contaminated water, supply/quality issues | *"There is no running water in our neighborhood."* |
| `2` | `electricity` | Power outages, damaged poles, exposed wires, electrical supply issues | *"Several houses are experiencing a power outage."* |
| `3` | `waste` | Uncollected waste, overflowing containers, illegal dumping, disposal issues | *"Household rubbish has not been collected."* |

---

## Repository Structure

```text
CMind-AI-Model/
├── .gitattributes                                # Git LFS tracking for *.safetensors and *.bin
├── app.py                                        # Gradio web UI to test the model interactively
├── README.md                                     # Project documentation
├── requirements.txt                              # Python dependencies (inference, UI, and training)
├── dataset/
│   └── CMind_English_Diverse_4000.csv            # 4,000-row synthetic English dataset (~1.5 MB, 160 template groups)
├── notebooks/
│   └── CMind_Training_Model_Comparison.ipynb     # Colab notebook: DistilBERT training & 3-model comparison
└── CMind_English_DistilBERT/                     # Saved fine-tuned model & tokenizer artifacts
    ├── config.json                               # Model architecture and id2label/label2id config (850 B)
    ├── model.safetensors                         # Model weights (~255 MB / 267,838,720 B, Git LFS)
    ├── tokenizer.json                            # Fast tokenizer definition and vocabulary (~711 KB)
    ├── tokenizer_config.json                     # Tokenizer configuration (uncased BertTokenizer, 351 B)
    └── training_args.bin                         # Saved Hugging Face TrainingArguments (~5.3 KB, Git LFS)
```

> **Note:** Large binary files (`*.safetensors`, `*.bin`) are stored with **Git LFS**. Because the model was saved with `transformers` `5.27.1`, tokenizer assets are stored in `tokenizer.json` and `tokenizer_config.json` rather than separate `vocab.txt` / `special_tokens_map.json` files.

---

## Quick Start

### 1. Clone the Repository (with Git LFS)

Install [Git LFS](https://git-lfs.com/) so the actual model weights are downloaded instead of pointer files:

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

Or install everything (including training & comparison notebook packages):

```bash
python -m pip install -r requirements.txt
```

> Using `python -m pip` works across platforms and avoids Windows Application Control blocks on `pip.exe`. The saved model reports `transformers_version: "5.27.1"`.

### 3. Test with the Gradio Web UI

```bash
python app.py
```

Open the local URL printed in the terminal (default `http://127.0.0.1:7860`) to enter English complaints, view all four class confidence scores, see a manual-review warning when confidence is below `75%`, and test built-in examples (including ambiguous edge cases).

### 4. Run Inference in Python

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

### Saved Model Artifacts (`CMind_English_DistilBERT/`)

Verified from [`config.json`](CMind_English_DistilBERT/config.json), [`tokenizer_config.json`](CMind_English_DistilBERT/tokenizer_config.json), [`tokenizer.json`](CMind_English_DistilBERT/tokenizer.json), and `model.safetensors`:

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
| Max length settings | `model_max_length: 512` (`tokenizer_config.json`); `truncation.max_length: 128` (`tokenizer.json`); `256` explicitly passed in `app.py` & notebook |
| Tensors / weight dtype | `104` tensors / `float32` (`267,838,720` bytes, `66,956,548` parameters) |
| Class head shape | `classifier.weight`: `[4, 768]`, `classifier.bias`: `[4]` |
| Transformers version | `5.27.1` |

### Training Settings (verified from `training_args.bin` & notebook)

| Setting | Value |
| :--- | :--- |
| Environment | Google Colab (T4 / single CUDA GPU recommended) |
| Output directory | `./cmind_distilbert_results` |
| Training / Evaluation batch size | `8` / `8` |
| Epochs | `3` |
| Learning rate | `2e-5` (`0.00002`), linear scheduler, `warmup_steps: 0` |
| Optimizer | `adamw_torch_fused` |
| Weight decay | `0.01` |
| Mixed precision | `fp16: True` (when CUDA is available) |
| Evaluation / Save strategy | `epoch` / `epoch` (`save_steps: 500`) |
| Best checkpoint selection | `weighted_f1` (`load_best_model_at_end: True`, `greater_is_better: True`) |
| Logging steps | `20` |
| Random seed | `42` |
| Train / Validation / Test split | Group-aware 70% / 15% / 15% (`GroupShuffleSplit`, seed `42`) |

---

## Training & Model Comparison Notebook

[`notebooks/CMind_Training_Model_Comparison.ipynb`](notebooks/CMind_Training_Model_Comparison.ipynb) (26 cells, Google Colab) implements the end-to-end training, evaluation, and model comparison pipeline:

1. **Runtime & setup:** Checks Python/PyTorch/CUDA, installs dependencies, and sets `SEED = 42`.
2. **Dataset upload & validation:** Loads a UTF-8 CSV via `google.colab.files.upload()`, trims/lowercases `text`, `language`, and `category`, retains English rows (`en`/`english`) and valid labels (`road`, `water`, `electricity`, `waste`), and assigns fallback unique IDs for blank `incident_group` entries.
3. **Group-aware splitting:** Performs a two-stage `GroupShuffleSplit` (`70%` train / `15%` validation / `15%` test, `seed=42`) and asserts zero `incident_group` overlap across splits.
4. **Fine-tuned DistilBERT:** Tokenizes with `max_length=256`, trains `distilbert-base-uncased` for 3 epochs, selects the best checkpoint by `weighted_f1`, evaluates once on the held-out test set, plots the confusion matrix, and saves/zips the model to `/content/CMind_English_DistilBERT`.
5. **Traditional ML baselines (same split):** Evaluates two scikit-learn pipelines on the exact same train and held-out test partitions, reporting **Accuracy**, **Macro-F1**, and **Weighted F1**, and exporting `CMind_model_comparison_test_metrics.csv`:
   - **Baseline 1 — TF-IDF + Logistic Regression:** `TfidfVectorizer(lowercase=True, ngram_range=(1, 2), max_features=50000, sublinear_tf=True)` + `LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)`
   - **Baseline 2 — TF-IDF + Linear SVM:** `TfidfVectorizer(lowercase=True, ngram_range=(1, 2), max_features=50000, sublinear_tf=True)` + `LinearSVC(class_weight="balanced", random_state=42)`
6. **Sample inference:** Includes a `predict_category(report_text)` cell returning ranked category probabilities.

> **Notebook notes:**
> - Saved cell outputs in the committed notebook are cleared (`execution_count: None`), and `CMind_model_comparison_test_metrics.csv` is not committed in this repository—run the notebook end-to-end in Colab to generate fresh comparison metrics.
> - Cells 8 and 22 use `from google.colab import files` (Colab-specific).
> - In Cell 16, `Trainer(..., tokenizer=tokenizer, ...)` should be changed to `processing_class=tokenizer` when running on `transformers>=5.x`.

---

## Dataset (`dataset/CMind_English_Diverse_4000.csv`)

### Summary Statistics (verified directly from the CSV)

| Property | Value |
| :--- | :--- |
| File | [`dataset/CMind_English_Diverse_4000.csv`](dataset/CMind_English_Diverse_4000.csv) (`1,552,762` bytes, UTF-8) |
| Total rows / columns | `4,000` rows × `9` columns |
| Missing / blank values | `0` across all columns |
| Unique `report_id` / `text` | `4,000` / `4,000` (`0` exact or lowercased duplicates, `0` conflicting labels) |
| Language | `en` (`4,000` rows) |
| Categories | Balanced: `road` (`1,000`), `water` (`1,000`), `electricity` (`1,000`), `waste` (`1,000`) |
| `incident_group` | `160` distinct template groups (`40` per category, `25` rows per group) |
| `location` | `10` Ethiopian cities (`400` rows each): Adama, Arba Minch, Bishoftu, Dilla, Hawassa, Hossana, Jimma, Nekemte, Shashamane, Wolaita Sodo |
| `priority` | `medium` (`4,000` rows) |
| `source` / `verified` | `synthetic_generated` (`4,000`) / `False` (`4,000`) |
| Complaint word length | Min `31`, avg `48.2`, max `61` words |

### CSV Columns

| Column | Description | Example |
| :--- | :--- | :--- |
| `report_id` | Unique report identifier | `CMIND_00556` |
| `text` | English complaint description | *"People in the neighbourhood are asking for help with a blocked drainage channel..."* |
| `language` | Language code (`en`) | `en` |
| `category` | Target label (`road`, `water`, `electricity`, `waste`) | `road` |
| `incident_group` | Template group ID used for group-aware splitting | `ROAD_TEMPLATE_23` |
| `source` | Data provenance marker | `synthetic_generated` |
| `verified` | Human-verification flag | `False` |
| `location` | Ethiopian city name | `Hossana` |
| `priority` | Priority level | `medium` |

> **Provenance Warning:** Every row in `CMind_English_Diverse_4000.csv` is marked `synthetic_generated` and `verified=False`. It is a **synthetic template-grouped dataset**—not 4,000 independently collected real Ethiopian citizen complaints. Grouping by `incident_group` keeps all 25 rows of each template inside a single split, which helps prevent template leakage, but evaluation on real citizen reports is still required.

### Dataset Evolution (from Senior Project Reports)

| Stage | Records | Unique Texts | Notes |
| :--- | :---: | :---: | :--- |
| Planned real-data target (Nov 18, 2026 spec) | 4,000 | — | Collection target for genuine, consented citizen reports (1,000 per category) |
| Initial inspected dataset (Dec 22, 2026 report) | 2,800 | 82 | Contained 2,718 repeated text occurrences (~97.07% duplicates) |
| Improved 2,800-record dataset (Dec 22, 2026 report) | 2,800 | 2,800 | 0 exact duplicates; `location` and `priority` empty across all rows |
| Current repo dataset (`CMind_English_Diverse_4000.csv`) | 4,000 | 4,000 | Synthetic, template-grouped (`160` groups × `25` rows), 10 Ethiopian cities, 0 missing values |

---

## Experimental Results

### Current Retrained Model & Comparison Notebook

The saved weights in `CMind_English_DistilBERT/` were retrained (`output_dir: ./cmind_distilbert_results`), and `notebooks/CMind_Training_Model_Comparison.ipynb` has no saved cell outputs or committed `CMind_model_comparison_test_metrics.csv`. Re-run the notebook in Google Colab to populate and record fresh held-out test metrics comparing:

| Model | Accuracy | Macro-F1 | Weighted F1 |
| :--- | :---: | :---: | :---: |
| Baseline: TF-IDF + Logistic Regression | *Run notebook* | *Run notebook* | *Run notebook* |
| Additional: TF-IDF + Linear SVM | *Run notebook* | *Run notebook* | *Run notebook* |
| Final: tuned DistilBERT | *Run notebook* | *Run notebook* | *Run notebook* |

### Earlier Reported Results (Historical — Dec 22, 2026 Report)

The figures below are **historical results from earlier experiments** documented in the Dec 22, 2026 report (not re-verified on the current `CMind_English_DistilBERT/` checkpoint or `CMind_English_Diverse_4000.csv`):

- **Small-dataset baseline (16 reports: 11 train / 2 val / 3 test):** `33.33%` test accuracy, weighted precision, recall, and F1.
- **Earlier training run (3 epochs, 1,050 steps, train loss `0.0428`, val loss `0.000783`):** `100%` validation accuracy/precision/recall/F1.
- **Earlier held-out test split (600 records: Road `161`, Water `158`, Electricity `137`, Waste `144`):** `1.00` precision/recall/F1 across all classes (`100%` accuracy). *Flagged for potential duplicate leakage due to repeated texts in the initial dataset.*
- **Manual complaint evaluation (40 written English examples, 10 per category):** **38/40 (`95%` accuracy)** — Road `9/10` (`90%`), Water `10/10` (`100%`), Electricity `10/10` (`100%`), Waste `9/10` (`90%`).
  - Misclassification: *"Construction materials are blocking half of the road."* → predicted `waste` (`78.05%`), expected `road`.
  - Lower-confidence correct: *"A broken power pole is leaning dangerously beside the road."* → predicted `electricity` (`71.51%`).
  - *Initial functional assessment only—not a definitive independent benchmark.*

---

## Limitations & Next Steps

1. **English-only baseline:** Trained and evaluated only on English text; Amharic (`am`) and Afaan Oromoo (`om`) reports are filtered out by the notebook.
2. **Synthetic training data:** `CMind_English_Diverse_4000.csv` is entirely synthetic (`source=synthetic_generated`, `verified=False`). Template diversity and group splitting reduce leakage, but cannot replace genuine citizen complaints.
3. **Uncommitted comparison metrics:** The 3-model comparison results (`CMind_model_comparison_test_metrics.csv`) and confusion matrix are not yet saved inside the repo.
4. **Ambiguous / multi-category complaints:** Reports overlapping two categories (e.g., construction debris blocking a road, or a broken utility pole beside a road) require clear labeling guidelines and human verification.
5. **Recommended next steps:**
   - Collect, anonymize, and human-verify independently written real-world English citizen complaints.
   - Keep real and synthetic data strictly separated (never include synthetic rows in the final held-out test set).
   - Run the comparison notebook end-to-end and commit `CMind_model_comparison_test_metrics.csv` plus the confusion matrix and split counts.
   - Update Cell 16 (`tokenizer=tokenizer` → `processing_class=tokenizer`) for full `transformers` 5.x compatibility.
   - Perform error analysis, confidence calibration, and ongoing monitoring once integrated into CMind.

---

## Source Documents & Author

This README reflects the current files in `CMind_English_DistilBERT/`, `dataset/`, `notebooks/`, `app.py`, and `requirements.txt`, along with historical context from the senior project reports:

1. *The Dataset for the AI Feature in Our Senior Project* (11/18/2026) — dataset plan, CSV schema, cleaning rules, and baseline training setup.
2. *AI Model for Public Infrastructure Complaint Classification Report* (12/22/2026) — dataset inspection, earlier experiments, limitations, and research notes.

- **Author:** Aklilu Desalegn (`UGR/30121/15`)
- **Advisor:** Mr. Wendirad Demelash Tiku
- **Institution:** Adama Science and Technology University — Department of Software Engineering
