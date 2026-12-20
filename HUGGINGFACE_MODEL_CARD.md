# Trilingual Sentiment LoRA

This model is a trilingual sentiment analyzer for English, Arabic, and French.

It uses `FacebookAI/xlm-roberta-base` with a LoRA adapter for three-way
sentiment classification:

- negative
- neutral
- positive

## Languages

- English
- Arabic
- French

## Usage

The local app can be started with `run_project.ps1` or the desktop shortcut.
It opens:

- Streamlit app: `http://localhost:8501`
- FastAPI docs: `http://127.0.0.1:8000/docs`
- Hugging Face model page: `https://huggingface.co/osamanaguib/trilingual-sentiment-lora`

## Notes

If a Hugging Face model card mentions Spanish, replace that text with French.
The intended project language set is English, Arabic, and French.
