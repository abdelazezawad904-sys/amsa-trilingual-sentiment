# AMSA — AI-Based Multilingual Sentiment Analysis System

**AMSA (Advanced Multilingual Sentiment Analyzer)** is a graduation project developed at **Damietta University — Faculty of Computers and Artificial Intelligence (FCAI)** under the supervision of **Prof. Ahmed Mohammed Rabie**.

AMSA classifies sentiment (**Negative**, **Neutral**, **Positive**) across **Arabic** (Modern Standard Arabic plus Egyptian, Levantine, and Gulf dialects), **English**, and **French**—including code-switched text—using an **XLM-RoBERTa-base** backbone fine-tuned with **PEFT LoRA** adapters, paired with a **FastAPI** backend, a **Streamlit** dashboard, **Plotly** visualizations, and automated **PDF/CSV** reporting.

- **Base Model:** [`FacebookAI/xlm-roberta-base`](https://huggingface.co/FacebookAI/xlm-roberta-base) (278M parameters)
- **LoRA Adapter:** [`osamanaguib/trilingual-sentiment-lora`](https://huggingface.co/osamanaguib/trilingual-sentiment-lora)

---

## System Architecture

```mermaid
flowchart LR
    U["User / Researcher"] --> UI["Streamlit Dashboard (Port 8501)"]
    APIUser["External API Consumer"] --> API["FastAPI REST Server (Port 8000 /docs)"]
    UI --> API
    API --> Pre["Preprocessing & UTF-8 / Latin-1 CSV Loader"]
    Pre --> AI["XLM-RoBERTa-base + PEFT LoRA Classifier (lru_cache)"]
    AI -->|Model unavailable| Fallback["Offline Rule-Based Fallback"]
    AI --> Report["CSV & Arabic-Reshaped PDF Report Builder (Pillow / BiDi)"]
    Fallback --> Report
```

---

## Key Results & LoRA Efficiency

Evaluated across **5,500 test samples** (with an RTX 3060 6 GB GPU for training/latency benchmarks):

| Metric | Result |
|---|---|
| **Test Accuracy** | **91.5%** |
| **Macro F1-Score** | **0.914 (91.4%)** |
| **Single-Text Latency** | ~42 ms (GPU) / ~185 ms (CPU) |
| **Batch Throughput** | ~9.8 s per 1,000-row CSV (GPU) |

### Full Fine-Tuning vs. LoRA (`r=16, alpha=32, FP16`)

| Resource Metric | Full Fine-Tuning | AMSA LoRA Adapter | Improvement |
|---|---:|---:|---:|
| **Trainable Parameters** | ~278M | **2.4M** | **~99.1% reduction** |
| **Peak VRAM Usage** | ~22.0 GB | **~5.8 GB** | **~73.6% less VRAM** |
| **Training Time / Epoch** | ~48 min | **~11 min** | **~4.4× faster** |
| **Checkpoint Size** | ~1.1 GB | **~26 MB** | **~97.6% smaller** |

---

## Project Structure

```text
amsa-trilingual-sentiment/
├── main.py                              # Streamlit interactive dashboard
├── requirements.txt                     # Python dependencies
├── run_project.ps1                      # One-click PowerShell launcher (ports 8000 & 8501)
├── run_project.bat                      # Windows batch wrapper for run_project.ps1
├── HUGGINGFACE_MODEL_CARD.md            # Hugging Face model & adapter notes
├── .streamlit/
│   └── config.toml                      # Streamlit server configuration
├── src/
│   ├── api/
│   │   ├── api.py                       # lru_cache model loader, inference & rule-based fallback
│   │   ├── reporting.py                 # CSV batch processor & multi-page Arabic/LTR PDF generator
│   │   └── server.py                    # FastAPI app & REST endpoints
│   ├── helpers/
│   │   ├── config.py                    # Config loader with safe defaults
│   │   └── config.json                  # Model architecture metadata
│   ├── models/
│   │   └── pipeline.py                  # Generic Hugging Face / fallback pipeline class
│   ├── assets/                          # Static assets placeholder
│   └── tests/                           # Test module package
├── data/                                # Evaluation datasets (MSA, dialects, multilingual test sets)
├── docs/                                # Project research paper (PDF) & presentation (PPTX)
├── LICENSE
└── README.md
```

---

## Quickstart

### Prerequisites
- Python **3.10+** (tested with Python 3.11)
- Internet access on first run to download `FacebookAI/xlm-roberta-base` and `osamanaguib/trilingual-sentiment-lora` (or an offline `huggingface/` cache directory in the project root)

### Option 1: One-Click Windows Launcher
```powershell
.\run_project.ps1
```
This sets up `.venv`, installs `requirements.txt`, starts FastAPI on `http://127.0.0.1:8000/docs`, and launches Streamlit on `http://localhost:8501`.

### Option 2: Manual Setup (Cross-Platform)
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate
pip install -r requirements.txt

# Allow Hugging Face download on first run (omit or set to 0 for offline rule-based / local cache)
export AMSA_ALLOW_MODEL_DOWNLOAD=1   # Windows PowerShell: $env:AMSA_ALLOW_MODEL_DOWNLOAD="1"

# Terminal 1 — FastAPI Backend
uvicorn src.api.server:app --host 127.0.0.1 --port 8000

# Terminal 2 — Streamlit Frontend
streamlit run main.py --server.port 8501
```

---

## REST API Endpoints

Interactive Swagger documentation is served at `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/analyze` | Analyze sentiment for a single JSON text payload (`{"text": "..."}`) |
| `POST` | `/analyze-csv` | Batch-analyze a CSV file and return JSON summary or CSV export |
| `POST` | `/analyze-text-pdf` | Analyze a single text input and return a downloadable PDF report |
| `POST` | `/analyze-csv-pdf` | Analyze a CSV batch and return a multi-page visual PDF dashboard |

Example request:
```bash
curl -X POST "http://127.0.0.1:8000/analyze" \
  -H "Content-Type: application/json" \
  -d '{"text": "الخدمة ممتازة والتطبيق سريع جداً"}'
```

---

## Datasets & Documentation

- **`data/`**: Contains multilingual evaluation files (`AMSA_TestSet_WithGroundTruth.csv`, `AMSA_Dialects_TestSet_WithGroundTruth.csv`, unlabeled variants, and `AMSA_Fun_Test_Sentences.txt`).
- **`docs/`**: Contains the formal project paper (`AMSA_Project_Paper.pdf`) and presentation deck (`AMSA_Presentation_With_Baseline_Evaluation.pptx`).

---

## License

This project is released under the [MIT License](LICENSE).
