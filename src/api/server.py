from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

# Import analyze_sentiment using an absolute import based on root path
from src.api.api import analyze_sentiment
from src.api.reporting import analyze_csv_content, analyze_text_record, build_pdf_report, dataframe_to_csv_bytes

app = FastAPI(
    title="Trilingual Sentiment Analysis API",
    description="API for Trilingual Sentiment Analysis utilizing XLM-R with LoRA.",
    version="1.0.0"
)

class SentimentRequest(BaseModel):
    text: str


@app.post("/analyze", summary="Analyze sentiment")
def analyze(request: SentimentRequest):
    """
    Analyzes the sentiment of a given text in English, Arabic, or French.
    Returns the predicted label and confidence scores.
    """
    return analyze_sentiment(request.text)


@app.post("/analyze-csv", summary="Analyze CSV and download results as CSV")
async def analyze_csv(
    file: UploadFile = File(..., description="CSV file containing a text column."),
    text_column: str | None = Form(None, description="Optional column name. If empty, the first text-like column is used."),
):
    """
    Upload a CSV file and receive a new CSV containing text, sentiment,
    confidence, and class scores.
    """
    try:
        result_df = analyze_csv_content(await file.read(), text_column)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return Response(
        content=dataframe_to_csv_bytes(result_df),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="sentiment_results.csv"'},
    )


@app.post("/analyze-csv-pdf", summary="Analyze CSV and download PDF report")
async def analyze_csv_pdf(
    file: UploadFile = File(..., description="CSV file containing a text column."),
    text_column: str | None = Form(None, description="Optional column name. If empty, the first text-like column is used."),
):
    """
    Upload a CSV file and receive a PDF dashboard report with KPI cards,
    donut/pie/bar charts, word cloud, score matrix, line chart, and area chart.
    """
    try:
        result_df = analyze_csv_content(await file.read(), text_column)
        pdf_bytes = build_pdf_report(result_df.to_dict("records"), "CSV Sentiment Report", file.filename or "Uploaded CSV")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="sentiment_report.pdf"'},
    )


@app.post("/analyze-text-pdf", summary="Analyze text and download PDF report")
def analyze_text_pdf(request: SentimentRequest):
    """
    Analyze one text input and receive a PDF report for that single result.
    """
    try:
        record = analyze_text_record(request.text)
        pdf_bytes = build_pdf_report([record], "Text Sentiment Report", "Manual text")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="sentiment_text_report.pdf"'},
    )
