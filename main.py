from io import BytesIO
import re
from textwrap import wrap

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

from src.api.api import analyze_sentiment
from src.api.reporting import build_pdf_report as build_api_pdf_report

try:
    import arabic_reshaper
    from bidi.algorithm import get_display
except ImportError:
    arabic_reshaper = None
    get_display = None


LABELS = ["negative", "neutral", "positive"]
SENTIMENT_COLORS = {
    "negative": "#dc2626",
    "neutral": "#d97706",
    "positive": "#059669",
}


st.set_page_config(
    page_title="Trilingual Sentiment Analyzer",
    page_icon=":speech_balloon:",
    layout="centered",
    initial_sidebar_state="collapsed",
)


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stApp {
        background: #0f172a;
    }
    .block-container {
        max-width: 900px;
        background: #0f172a;
        padding: 2.6rem 3.2rem 3rem 3.2rem !important;
    }
    .header-section {
        text-align: center;
        margin-bottom: 2.4rem;
    }
    .title {
        font-size: 2.7rem;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 0.5rem;
        letter-spacing: 0;
    }
    .subtitle {
        color: #334155;
        font-size: 1.08rem;
        font-weight: 600;
        line-height: 1.6;
    }
    .language-badges {
        display: flex;
        justify-content: center;
        gap: 0.75rem;
        margin-top: 1.2rem;
        flex-wrap: wrap;
    }
    .badge {
        background: rgba(30, 58, 138, 0.28);
        color: #dbeafe;
        padding: 0.5rem 1rem;
        border-radius: 999px;
        border: 1px solid rgba(96, 165, 250, 0.45);
        font-size: 0.9rem;
        font-weight: 700;
    }
    .example-section {
        background: #111827;
        border-radius: 14px;
        padding: 1rem 1.35rem;
        margin: 1.5rem 0;
        border: 1px solid #1e293b;
    }
    .example-title {
        font-weight: 800;
        color: #e2e8f0;
        font-size: 1rem;
        margin-bottom: 0.5rem;
    }
    .example-text {
        color: #94a3b8;
        font-size: 0.95rem;
        font-style: italic;
        font-weight: 500;
    }
    .stTextArea textarea {
        border-radius: 16px !important;
        border: 2px solid #334155 !important;
        background: #111827 !important;
        color: #f8fafc !important;
        font-size: 1.05rem !important;
        padding: 1rem !important;
        transition: all 0.3s ease !important;
        font-family: 'Inter', sans-serif !important;
    }
    .stTextArea textarea:focus {
        border-color: #7c3aed !important;
        box-shadow: 0 0 0 4px rgba(124, 58, 237, 0.15) !important;
    }
    .stTextArea label, .stSelectbox label, .stFileUploader label {
        font-weight: 700 !important;
        color: #e2e8f0 !important;
        font-size: 1.05rem !important;
    }
    .attach-row {
        display: flex;
        align-items: center;
        gap: 0.7rem;
        color: #94a3b8;
        font-size: 0.9rem;
        margin: -0.2rem 0 1.2rem 0;
    }
    div[data-testid="stPopover"] button {
        width: 44px;
        height: 44px;
        border-radius: 999px !important;
        background: #1e3a8a !important;
        color: #ffffff !important;
        border: none !important;
        font-weight: 900 !important;
        font-size: 1.1rem !important;
        box-shadow: 0 5px 16px rgba(30, 58, 138, 0.35) !important;
    }
    .stButton button {
        background: rgba(30, 58, 138, 0.32) !important;
        color: #dbeafe !important;
        border: 1px solid rgba(96, 165, 250, 0.42) !important;
        border-radius: 999px !important;
        font-weight: 800 !important;
    }
    .analyze-btn button {
        width: 100%;
        background: linear-gradient(135deg, #1e3a8a 0%, #7c3aed 100%) !important;
        color: white !important;
        border-radius: 16px !important;
        font-weight: 800 !important;
        border: none !important;
        padding: 1rem 2rem !important;
        font-size: 1.12rem !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 6px 20px rgba(124, 58, 237, 0.4) !important;
    }
    .result-card {
        background: #111827;
        border-radius: 24px;
        padding: 2.2rem;
        margin-top: 2rem;
        border: 1px solid #1e293b;
        box-shadow: 0 14px 35px rgba(0, 0, 0, 0.24);
    }
    .sentiment-tag {
        text-align: center;
        font-weight: 900;
        font-size: 1.5rem;
        color: white;
        padding: 1.15rem;
        border-radius: 20px;
        margin-bottom: 1.5rem;
        text-transform: uppercase;
    }
    div[data-testid="stMetric"] {
        background: #111827;
        border-radius: 16px;
        padding: 1.1rem;
        border: 1px solid #1e293b;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.16);
    }
    .stDownloadButton button {
        border-radius: 14px !important;
        font-weight: 700 !important;
    }
    .footer {
        text-align: center;
        color: #94a3b8;
        font-size: 0.95rem;
        margin-top: 3rem;
        padding-top: 2rem;
        border-top: 2px solid #e2e8f0;
        font-weight: 600;
    }
    @media (max-width: 760px) {
        .block-container {
            padding: 2rem 1.35rem !important;
        }
        .title {
            font-size: 2rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def normalize_scores(scores: dict) -> dict:
    return {label: float(scores.get(label, 0.0)) for label in LABELS}


def analyze_text(text: str) -> dict:
    result = analyze_sentiment(text)
    scores = normalize_scores(result.get("scores", {}))
    sentiment = str(result.get("sentiment", "neutral")).lower()
    confidence = scores.get(sentiment, max(scores.values()) if scores else 0.0)

    return {
        "text": text,
        "sentiment": sentiment,
        "confidence": round(float(confidence), 4),
        **{label: round(scores[label], 4) for label in LABELS},
    }


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def score_chart(scores: dict, title: str) -> go.Figure:
    values = [float(scores.get(label, 0.0)) for label in LABELS]
    fig = go.Figure(
        data=[
            go.Bar(
                x=[label.title() for label in LABELS],
                y=values,
                marker_color=[SENTIMENT_COLORS[label] for label in LABELS],
                text=[f"{value:.1%}" for value in values],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Confidence: %{y:.2%}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=title,
        height=360,
        margin=dict(l=35, r=20, t=55, b=40),
        plot_bgcolor="#111827",
        paper_bgcolor="#111827",
        font=dict(color="#e2e8f0", family="Inter"),
        xaxis=dict(title="Sentiment", color="#e2e8f0", gridcolor="#1e293b"),
        yaxis=dict(range=[0, 1], tickformat=".0%", title="Confidence", color="#e2e8f0", gridcolor="#1e293b"),
    )
    return fig


def distribution_chart(df: pd.DataFrame) -> go.Figure:
    counts = df["sentiment"].value_counts().reindex(LABELS, fill_value=0)
    fig = go.Figure(
        data=[
            go.Bar(
                x=[label.title() for label in LABELS],
                y=[int(counts[label]) for label in LABELS],
                marker_color=[SENTIMENT_COLORS[label] for label in LABELS],
                text=[str(int(counts[label])) for label in LABELS],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Rows: %{y}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title="Sentiment Distribution",
        height=360,
        margin=dict(l=35, r=20, t=55, b=40),
        plot_bgcolor="#111827",
        paper_bgcolor="#111827",
        font=dict(color="#e2e8f0", family="Inter"),
        xaxis=dict(title="Sentiment", color="#e2e8f0", gridcolor="#1e293b"),
        yaxis=dict(title="Rows", rangemode="tozero", color="#e2e8f0", gridcolor="#1e293b"),
    )
    return fig


def average_score_chart(df: pd.DataFrame) -> go.Figure:
    averages = df[LABELS].mean().reindex(LABELS)
    return score_chart(averages.to_dict(), "Average Confidence Scores")


def get_pdf_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    font_file = "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"
    try:
        return ImageFont.truetype(font_file, size)
    except OSError:
        return ImageFont.load_default()


def display_pdf_text(text: str) -> str:
    text = str(text)
    if re.search(r"[\u0600-\u06FF]", text) and arabic_reshaper and get_display:
        return get_display(arabic_reshaper.reshape(text))
    return text


def has_arabic(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", str(text)))


def rgb(hex_color: str) -> tuple[int, int, int]:
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))


def draw_wrapped_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    xy: tuple[int, int],
    font,
    fill,
    width: int,
    line_gap: int = 8,
) -> int:
    x, y = xy
    safe_text = str(text).replace("\n", " ")
    for line in wrap(safe_text, width=width):
        prepared_line = display_pdf_text(line)
        line_x = x
        if has_arabic(line):
            box_width = width * max(8, int(font.size * 0.58))
            line_x = x + box_width - int(draw.textlength(prepared_line, font=font))
        draw.text((line_x, y), prepared_line, font=font, fill=fill)
        y += font.size + line_gap
    return y


def draw_bar_chart(
    draw: ImageDraw.ImageDraw,
    origin: tuple[int, int],
    size: tuple[int, int],
    title: str,
    values: dict,
    max_value: float,
    value_suffix: str,
) -> None:
    x, y = origin
    width, height = size
    title_font = get_pdf_font(30, bold=True)
    label_font = get_pdf_font(22)
    draw.text((x, y), title, font=title_font, fill=(15, 23, 42))
    chart_top = y + 58
    chart_bottom = y + height
    bar_width = 118
    gap = 78
    base_x = x + 40

    draw.line((x + 20, chart_bottom, x + width - 20, chart_bottom), fill=(203, 213, 225), width=3)
    for index, label in enumerate(LABELS):
        value = float(values.get(label, 0.0))
        bar_height = int((value / max_value) * (chart_bottom - chart_top - 42)) if max_value else 0
        bx = base_x + index * (bar_width + gap)
        by = chart_bottom - bar_height
        draw.rounded_rectangle((bx, by, bx + bar_width, chart_bottom), radius=12, fill=rgb(SENTIMENT_COLORS[label]))
        display_value = f"{value:.1%}" if value_suffix == "%" else str(int(value))
        draw.text((bx, max(chart_top, by - 34)), display_value, font=label_font, fill=(15, 23, 42))
        draw.text((bx, chart_bottom + 14), label.title(), font=label_font, fill=(71, 85, 105))


def draw_donut_chart(
    draw: ImageDraw.ImageDraw,
    center: tuple[int, int],
    radius: int,
    title: str,
    values: dict,
) -> None:
    title_font = get_pdf_font(30, bold=True)
    label_font = get_pdf_font(21)
    x, y = center
    total = sum(float(values.get(label, 0)) for label in LABELS)

    draw.text((x - radius, y - radius - 58), title, font=title_font, fill=(15, 23, 42))
    if total <= 0:
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(226, 232, 240))
    else:
        start = -90
        for label in LABELS:
            value = float(values.get(label, 0))
            extent = 360 * value / total
            draw.pieslice(
                (x - radius, y - radius, x + radius, y + radius),
                start=start,
                end=start + extent,
                fill=rgb(SENTIMENT_COLORS[label]),
            )
            start += extent

    inner = int(radius * 0.58)
    draw.ellipse((x - inner, y - inner, x + inner, y + inner), fill="white")
    draw.text((x - 42, y - 15), str(int(total)), font=get_pdf_font(32, bold=True), fill=(15, 23, 42))

    legend_x = x + radius + 45
    legend_y = y - radius + 15
    for label in LABELS:
        value = float(values.get(label, 0))
        share = value / total if total else 0
        draw.rounded_rectangle((legend_x, legend_y, legend_x + 24, legend_y + 24), radius=5, fill=rgb(SENTIMENT_COLORS[label]))
        draw.text((legend_x + 38, legend_y - 2), f"{label.title()}  {share:.0%}", font=label_font, fill=(15, 23, 42))
        legend_y += 50


def draw_horizontal_chart(
    draw: ImageDraw.ImageDraw,
    origin: tuple[int, int],
    size: tuple[int, int],
    title: str,
    values: dict,
    colors: dict,
) -> None:
    x, y = origin
    width, _ = size
    title_font = get_pdf_font(30, bold=True)
    label_font = get_pdf_font(21)
    max_value = max([float(v) for v in values.values()] + [1])

    draw.text((x, y), title, font=title_font, fill=(15, 23, 42))
    row_y = y + 68
    for label, value in values.items():
        value = float(value)
        draw.text((x, row_y + 8), label, font=label_font, fill=(71, 85, 105))
        bar_x = x + 190
        bar_w = int((value / max_value) * (width - 250))
        draw.rounded_rectangle((bar_x, row_y, x + width, row_y + 36), radius=12, fill=(226, 232, 240))
        draw.rounded_rectangle((bar_x, row_y, bar_x + bar_w, row_y + 36), radius=12, fill=colors.get(label, (30, 58, 138)))
        draw.text((x + width + 18, row_y + 5), str(int(value)), font=label_font, fill=(15, 23, 42))
        row_y += 62


def word_counts_from_texts(texts: list[str]) -> dict:
    stop_words = {
        "the", "and", "for", "with", "this", "that", "very", "from", "are", "was", "were", "you", "your",
        "هذا", "هذه", "على", "الى", "إلى", "في", "من", "عن", "انا", "أنا", "جدا", "كان", "كانت",
        "est", "une", "des", "les", "dans", "pour", "avec", "pas", "tres", "très",
    }
    counts = {}
    for text in texts:
        for word in re.findall(r"[\w\u0600-\u06FF']+", str(text).lower()):
            cleaned = word.strip("'_")
            if len(cleaned) < 3 or cleaned in stop_words:
                continue
            counts[cleaned] = counts.get(cleaned, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: item[1], reverse=True)[:28])


def draw_word_cloud(draw: ImageDraw.ImageDraw, origin: tuple[int, int], title: str, counts: dict) -> None:
    x, y = origin
    title_font = get_pdf_font(30, bold=True)
    draw.text((x, y), title, font=title_font, fill=(15, 23, 42))
    if not counts:
        draw.text((x, y + 70), "No repeated words available.", font=get_pdf_font(22), fill=(100, 116, 139))
        return

    palette = [(30, 58, 138), (124, 58, 237), (5, 150, 105), (217, 119, 6), (220, 38, 38)]
    max_count = max(counts.values())
    cursor_x = x
    cursor_y = y + 68
    row_height = 0
    for index, (word, count) in enumerate(counts.items()):
        size = int(20 + (count / max_count) * 26)
        font = get_pdf_font(size, bold=index < 8)
        word_width = int(draw.textlength(word, font=font))
        if cursor_x + word_width > x + 500:
            cursor_x = x
            cursor_y += row_height + 18
            row_height = 0
        draw.text((cursor_x, cursor_y), display_pdf_text(word), font=font, fill=palette[index % len(palette)])
        cursor_x += word_width + 22
        row_height = max(row_height, size)


def draw_score_matrix(draw: ImageDraw.ImageDraw, origin: tuple[int, int], title: str, df: pd.DataFrame) -> None:
    x, y = origin
    title_font = get_pdf_font(30, bold=True)
    label_font = get_pdf_font(19, bold=True)
    small_font = get_pdf_font(18)
    cell = 78
    draw.text((x, y), title, font=title_font, fill=(15, 23, 42))

    y0 = y + 78
    for col_index, label in enumerate(LABELS):
        draw.text((x + 165 + col_index * cell, y0 - 34), label[:3].title(), font=label_font, fill=(71, 85, 105))

    for row_index, predicted in enumerate(LABELS):
        row_df = df[df["sentiment"] == predicted] if not df.empty else pd.DataFrame()
        draw.text((x, y0 + row_index * cell + 24), predicted.title(), font=label_font, fill=(71, 85, 105))
        for col_index, score_label in enumerate(LABELS):
            value = float(row_df[score_label].mean()) if not row_df.empty else 0.0
            intensity = int(245 - value * 120)
            fill = (intensity, min(245, intensity + 12), 255)
            x0 = x + 155 + col_index * cell
            y_cell = y0 + row_index * cell
            draw.rounded_rectangle((x0, y_cell, x0 + cell - 10, y_cell + cell - 10), radius=10, fill=fill, outline=(148, 163, 184), width=2)
            draw.text((x0 + 13, y_cell + 22), f"{value:.0%}", font=small_font, fill=(15, 23, 42))


def draw_pie_chart(draw: ImageDraw.ImageDraw, center: tuple[int, int], radius: int, title: str, values: dict) -> None:
    title_font = get_pdf_font(30, bold=True)
    label_font = get_pdf_font(21)
    x, y = center
    total = sum(float(values.get(label, 0)) for label in LABELS)

    draw.text((x - radius, y - radius - 58), title, font=title_font, fill=(15, 23, 42))
    if total <= 0:
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(226, 232, 240))
    else:
        start = -90
        for label in LABELS:
            value = float(values.get(label, 0))
            extent = 360 * value / total
            draw.pieslice(
                (x - radius, y - radius, x + radius, y + radius),
                start=start,
                end=start + extent,
                fill=rgb(SENTIMENT_COLORS[label]),
            )
            start += extent

    legend_x = x + radius + 42
    legend_y = y - radius + 18
    for label in LABELS:
        value = float(values.get(label, 0))
        share = value / total if total else 0
        draw.rounded_rectangle((legend_x, legend_y, legend_x + 24, legend_y + 24), radius=5, fill=rgb(SENTIMENT_COLORS[label]))
        draw.text((legend_x + 38, legend_y - 2), f"{label.title()}  {share:.0%}", font=label_font, fill=(15, 23, 42))
        legend_y += 50


def sample_series(values: list[float], max_points: int = 28) -> list[float]:
    if len(values) <= max_points:
        return values
    sampled = []
    step = len(values) / max_points
    for index in range(max_points):
        start = int(index * step)
        end = max(start + 1, int((index + 1) * step))
        chunk = values[start:end]
        sampled.append(sum(chunk) / len(chunk))
    return sampled


def draw_line_area_chart(
    draw: ImageDraw.ImageDraw,
    origin: tuple[int, int],
    size: tuple[int, int],
    title: str,
    values: list[float],
    color: tuple[int, int, int],
    fill_area: bool = False,
) -> None:
    x, y = origin
    width, height = size
    title_font = get_pdf_font(30, bold=True)
    small_font = get_pdf_font(18)
    values = sample_series([float(value) for value in values if value is not None])

    draw.text((x, y), title, font=title_font, fill=(15, 23, 42))
    chart_x = x + 36
    chart_y = y + 72
    chart_w = width - 72
    chart_h = height - 112
    bottom = chart_y + chart_h
    draw.line((chart_x, chart_y, chart_x, bottom, chart_x + chart_w, bottom), fill=(203, 213, 225), width=3)

    if not values:
        draw.text((chart_x + 20, chart_y + 80), "No data available.", font=small_font, fill=(100, 116, 139))
        return

    if len(values) == 1:
        values = values * 2

    max_value = max(max(values), 1.0)
    points = []
    for index, value in enumerate(values):
        px = chart_x + int((index / (len(values) - 1)) * chart_w)
        py = bottom - int((value / max_value) * chart_h)
        points.append((px, py))

    if fill_area:
        fill_color = tuple(min(255, int(channel + (255 - channel) * 0.68)) for channel in color)
        draw.polygon([(points[0][0], bottom), *points, (points[-1][0], bottom)], fill=fill_color)

    if len(points) > 1:
        draw.line(points, fill=color, width=5, joint="curve")
    for point in points:
        draw.ellipse((point[0] - 5, point[1] - 5, point[0] + 5, point[1] + 5), fill=color)


def build_pdf_report(records: list[dict], report_title: str, source_name: str) -> bytes:
    df = pd.DataFrame(records)
    page = Image.new("RGB", (1240, 1754), "white")
    draw = ImageDraw.Draw(page)

    title_font = get_pdf_font(46, bold=True)
    heading_font = get_pdf_font(30, bold=True)
    small_font = get_pdf_font(19)

    draw.rectangle((0, 0, 1240, 155), fill=(15, 23, 42))
    draw.text((70, 46), report_title, font=title_font, fill="white")
    draw.text((72, 108), display_pdf_text(f"Source: {source_name}"), font=small_font, fill=(226, 232, 240))

    total = len(df)
    counts = df["sentiment"].value_counts().reindex(LABELS, fill_value=0)
    dominant = counts.idxmax() if total else "neutral"
    avg_confidence = float(df["confidence"].mean()) if total else 0.0

    summary_cards = [
        ("Rows analyzed", str(total)),
        ("Dominant sentiment", dominant.title()),
        ("Average confidence", f"{avg_confidence:.1%}"),
    ]
    card_x = 70
    for title, value in summary_cards:
        draw.rounded_rectangle((card_x, 205, card_x + 330, 330), radius=18, fill=(248, 250, 252), outline=(226, 232, 240), width=2)
        draw.text((card_x + 24, 226), title, font=small_font, fill=(71, 85, 105))
        draw.text((card_x + 24, 266), value, font=heading_font, fill=(15, 23, 42))
        card_x += 375

    draw_bar_chart(
        draw,
        (70, 390),
        (520, 360),
        "Sentiment Distribution",
        {label: int(counts[label]) for label in LABELS},
        max(1, int(counts.max()) if total else 1),
        "rows",
    )
    averages = df[LABELS].mean().reindex(LABELS, fill_value=0).to_dict() if total else {label: 0 for label in LABELS}
    draw_bar_chart(draw, (665, 390), (520, 360), "Average Scores", averages, 1.0, "%")

    draw.text((70, 830), "Sample Results", font=heading_font, fill=(15, 23, 42))
    table_y = 885
    headers = ["#", "Sentiment", "Confidence", "Text"]
    col_x = [70, 130, 310, 485]
    draw.rectangle((70, table_y, 1170, table_y + 52), fill=(241, 245, 249))
    for idx, header in enumerate(headers):
        draw.text((col_x[idx], table_y + 14), header, font=small_font, fill=(15, 23, 42))
    table_y += 64

    for index, row in df.head(10).iterrows():
        draw.line((70, table_y - 10, 1170, table_y - 10), fill=(226, 232, 240), width=2)
        draw.text((70, table_y), str(index + 1), font=small_font, fill=(71, 85, 105))
        draw.text((130, table_y), str(row["sentiment"]).title(), font=small_font, fill=rgb(SENTIMENT_COLORS.get(row["sentiment"], "#64748b")))
        draw.text((310, table_y), f"{float(row['confidence']):.1%}", font=small_font, fill=(71, 85, 105))
        draw_wrapped_text(draw, str(row["text"])[:220], (485, table_y), small_font, (15, 23, 42), width=68, line_gap=4)
        table_y += 88
        if table_y > 1580:
            break

    draw.text((70, 1685), "Generated by Trilingual Sentiment Analyzer", font=small_font, fill=(100, 116, 139))

    page2 = Image.new("RGB", (1240, 1754), "white")
    draw2 = ImageDraw.Draw(page2)
    draw2.rectangle((0, 0, 1240, 155), fill=(15, 23, 42))
    draw2.text((70, 46), "Additional Analysis Diagrams", font=title_font, fill="white")
    draw2.text((72, 108), display_pdf_text(f"Source: {source_name}"), font=small_font, fill=(226, 232, 240))

    count_values = {label: int(counts[label]) for label in LABELS}
    draw_donut_chart(draw2, (295, 420), 150, "Sentiment Share", count_values)

    confidence_bands = {
        "High confidence": int((df["confidence"] >= 0.75).sum()) if total else 0,
        "Medium confidence": int(((df["confidence"] >= 0.5) & (df["confidence"] < 0.75)).sum()) if total else 0,
        "Low confidence": int((df["confidence"] < 0.5).sum()) if total else 0,
    }
    band_colors = {
        "High confidence": (5, 150, 105),
        "Medium confidence": (217, 119, 6),
        "Low confidence": (220, 38, 38),
    }
    draw_horizontal_chart(draw2, (660, 260), (420, 300), "Confidence Levels", confidence_bands, band_colors)

    predicted_score_means = {}
    for label in LABELS:
        subset = df[df["sentiment"] == label] if total else pd.DataFrame()
        predicted_score_means[label] = float(subset[label].mean()) if not subset.empty else 0.0
    draw_bar_chart(draw2, (70, 760), (520, 360), "Avg Score by Predicted Sentiment", predicted_score_means, 1.0, "%")

    margin_values = {}
    for label in LABELS:
        subset = df[df["sentiment"] == label] if total else pd.DataFrame()
        if subset.empty:
            margin_values[label] = 0.0
        else:
            score_rows = subset[LABELS].astype(float)
            top_two = score_rows.apply(lambda row: sorted(row, reverse=True)[:2], axis=1)
            margin_values[label] = float(top_two.apply(lambda scores: scores[0] - scores[1]).mean())
    draw_bar_chart(draw2, (665, 760), (520, 360), "Decision Margin by Sentiment", margin_values, 1.0, "%")

    draw2.text((70, 1260), "Reading Guide", font=heading_font, fill=(15, 23, 42))
    guide_y = 1320
    guide_lines = [
        "Sentiment Share shows the overall class mix.",
        "Confidence Levels separates clear predictions from uncertain ones.",
        "Avg Score by Predicted Sentiment shows how strongly each class was selected.",
        "Decision Margin compares the top score against the runner-up score.",
    ]
    for line in guide_lines:
        guide_y = draw_wrapped_text(draw2, line, (90, guide_y), small_font, (71, 85, 105), width=105, line_gap=6) + 10

    draw2.text((70, 1685), "Generated by Trilingual Sentiment Analyzer", font=small_font, fill=(100, 116, 139))

    page3 = Image.new("RGB", (1240, 1754), "white")
    draw3 = ImageDraw.Draw(page3)
    draw3.rectangle((0, 0, 1240, 155), fill=(15, 23, 42))
    draw3.text((70, 46), "Dashboard Layout", font=title_font, fill="white")
    draw3.text((72, 108), "Word Cloud + Matrix View", font=small_font, fill=(226, 232, 240))

    draw_word_cloud(draw3, (70, 230), "Word Cloud", word_counts_from_texts(df["text"].tolist() if total else []))
    draw_score_matrix(draw3, (670, 230), "Confusion Matrix", df)

    draw3.text((70, 760), "Dashboard Notes", font=heading_font, fill=(15, 23, 42))
    notes = [
        "KPI cards summarize the analyzed file.",
        "Pie / Donut chart shows class share.",
        "Bar charts compare sentiment counts, average scores, and confidence margins.",
        "Word Cloud highlights recurring words from the analyzed text.",
        "The matrix is score-based unless a future CSV true-label column is added.",
    ]
    notes_y = 820
    for note in notes:
        notes_y = draw_wrapped_text(draw3, note, (95, notes_y), small_font, (71, 85, 105), width=105, line_gap=6) + 12

    draw3.text((70, 1685), "Generated by Trilingual Sentiment Analyzer", font=small_font, fill=(100, 116, 139))

    page4 = Image.new("RGB", (1240, 1754), "white")
    draw4 = ImageDraw.Draw(page4)
    draw4.rectangle((0, 0, 1240, 155), fill=(15, 23, 42))
    draw4.text((70, 46), "Trend Charts", font=title_font, fill="white")
    draw4.text((72, 108), "Area Chart + Line Chart + Pie Chart", font=small_font, fill=(226, 232, 240))

    draw_pie_chart(draw4, (295, 420), 150, "Pie Chart", count_values)

    confidence_values = df["confidence"].astype(float).tolist() if total else []
    draw_line_area_chart(
        draw4,
        (650, 245),
        (500, 380),
        "Line Chart - Confidence Trend",
        confidence_values,
        (30, 58, 138),
        fill_area=False,
    )

    positive_share = []
    positive_count = 0
    for index, sentiment in enumerate(df["sentiment"].tolist(), start=1):
        if sentiment == "positive":
            positive_count += 1
        positive_share.append(positive_count / index)
    draw_line_area_chart(
        draw4,
        (70, 800),
        (1080, 440),
        "Area Chart - Cumulative Positive Share",
        positive_share,
        (5, 150, 105),
        fill_area=True,
    )

    draw4.text((70, 1325), "Chart Notes", font=heading_font, fill=(15, 23, 42))
    trend_notes = [
        "The line chart tracks confidence row by row.",
        "The area chart shows how the positive share changes as more rows are analyzed.",
        "The pie chart repeats the distribution in a classic report format.",
    ]
    trend_y = 1385
    for note in trend_notes:
        trend_y = draw_wrapped_text(draw4, note, (95, trend_y), small_font, (71, 85, 105), width=105, line_gap=6) + 12

    draw4.text((70, 1685), "Generated by Trilingual Sentiment Analyzer", font=small_font, fill=(100, 116, 139))

    buffer = BytesIO()
    page.save(buffer, format="PDF", resolution=100.0, save_all=True, append_images=[page2, page3, page4])
    return buffer.getvalue()


def render_summary_metrics(df: pd.DataFrame) -> None:
    counts = df["sentiment"].value_counts().reindex(LABELS, fill_value=0)
    total = len(df)
    avg_confidence = float(df["confidence"].mean()) if total else 0.0

    # Check for ground truth column
    gt_col = None
    for col in df.columns:
        if str(col).lower() in ("ground_truth", "groundtruth", "actual", "label", "target"):
            gt_col = col
            break

    if gt_col:
        correct = (df["sentiment"].astype(str).str.lower() == df[gt_col].astype(str).str.lower()).sum()
        accuracy = (correct / total) if total > 0 else 0.0
        
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Rows analyzed", total)
        col2.metric("Positive", int(counts["positive"]))
        col3.metric("Negative", int(counts["negative"]))
        col4.metric("Avg confidence", f"{avg_confidence:.1%}")
        col5.metric("Model Accuracy", f"{accuracy:.1%}")
    else:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Rows analyzed", total)
        col2.metric("Positive", int(counts["positive"]))
        col3.metric("Negative", int(counts["negative"]))
        col4.metric("Avg confidence", f"{avg_confidence:.1%}")


build_pdf_report = build_api_pdf_report


def analyze_dataframe(df: pd.DataFrame, text_column: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["text", "sentiment", "confidence", *LABELS])

    progress = st.progress(0, text="Analyzing CSV rows...")
    records = []
    total = len(df)
    for index, row in df.iterrows():
        text = str(row[text_column]).strip()
        if text:
            analysis = analyze_text(text)
            # Merge all other original columns
            for col in df.columns:
                if col not in analysis:
                    analysis[col] = row[col]
            records.append(analysis)
        progress.progress((index + 1) / total, text=f"Analyzing row {index + 1} of {total}")
    progress.empty()
    return pd.DataFrame(records)


st.markdown(
    """
    <div class='header-section'>
        <div class='title'>Trilingual Sentiment Analyzer</div>
        <div class='language-badges'>
            <span class='badge'>English</span>
            <span class='badge'>Arabic</span>
            <span class='badge'>French</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class='example-section'>
        <div class='example-title'>Try these examples:</div>
        <div class='example-text'>
            "I absolutely love this product!" - "هذا المنتج رائع جدا" - "C'est un mauvais film"
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

example_cols = st.columns(3)
examples = {
    "English": "I absolutely love this product. It is reliable and easy to use.",
    "Arabic": "هذا المنتج رائع جدا وأنا سعيد بتجربته.",
    "French": "Ce service est terrible, je suis decu.",
}
for column, (label, example) in zip(example_cols, examples.items()):
    if column.button(label, use_container_width=True):
        st.session_state["manual_text"] = example

manual_text = st.text_area(
    "Enter your text:",
    key="manual_text",
    height=140,
    placeholder="Type or paste any text in English, Arabic, or French...",
)

attach_col, note_col = st.columns([0.12, 0.88], vertical_alignment="center")
with attach_col:
    with st.popover("+", use_container_width=False):
        uploaded_file = st.file_uploader("Attach CSV", type=["csv"], label_visibility="visible")
with note_col:
    st.markdown("<div class='attach-row'>Attach CSV from the + button, or leave it empty to analyze the text.</div>", unsafe_allow_html=True)

csv_df = pd.DataFrame()
text_column = None
if uploaded_file:
    try:
        csv_df = pd.read_csv(uploaded_file)
    except UnicodeDecodeError:
        uploaded_file.seek(0)
        csv_df = pd.read_csv(uploaded_file, encoding="latin1")
    except Exception as exc:
        st.error(f"Could not read this CSV file: {exc}")

    if not csv_df.empty:
        text_like_columns = [
            column
            for column in csv_df.columns
            if pd.api.types.is_string_dtype(csv_df[column]) or csv_df[column].dtype == object
        ]
        default_columns = text_like_columns or list(csv_df.columns)
        text_column = st.selectbox("Text column", default_columns)
        st.dataframe(csv_df.head(5), use_container_width=True)

st.markdown("<div class='analyze-btn'>", unsafe_allow_html=True)
analyze_clicked = st.button("🔍 Analyze Sentiment", type="primary", use_container_width=True)

if analyze_clicked:
    try:
        if uploaded_file and not csv_df.empty and text_column:
            result_df = analyze_dataframe(csv_df, text_column)
            if result_df.empty:
                st.warning("No non-empty text rows were found in the selected column.")
            else:
                st.session_state["result_mode"] = "csv"
                st.session_state["csv_result_df"] = result_df
                st.session_state["csv_source_name"] = uploaded_file.name
                st.session_state.pop("manual_result", None)
        elif manual_text.strip():
            with st.spinner("Analyzing sentiment..."):
                st.session_state["result_mode"] = "text"
                st.session_state["manual_result"] = analyze_text(manual_text.strip())
                st.session_state.pop("csv_result_df", None)
        else:
            st.warning("Please enter text or attach a CSV file before analyzing.")
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")

result_mode = st.session_state.get("result_mode")
manual_result = st.session_state.get("manual_result")
result_df = st.session_state.get("csv_result_df")

if result_mode == "text" and manual_result:
    sentiment = manual_result["sentiment"]
    color = SENTIMENT_COLORS.get(sentiment, "#64748b")
    st.markdown(
        f"<div class='sentiment-tag' style='background:{color};'>{sentiment}</div>",
        unsafe_allow_html=True,
    )
    st.metric("Confidence Score", f"{manual_result['confidence']:.1%}")
    scores = {label: manual_result[label] for label in LABELS}
    st.plotly_chart(score_chart(scores, "Detailed Score Breakdown"), use_container_width=True)

    manual_df = pd.DataFrame([manual_result])
    col_csv, col_pdf = st.columns(2)
    col_csv.download_button(
        "Download result CSV",
        data=dataframe_to_csv_bytes(manual_df),
        file_name="sentiment_text_result.csv",
        mime="text/csv",
        use_container_width=True,
    )
    col_pdf.download_button(
        "Download PDF report",
        data=build_pdf_report([manual_result], "Text Sentiment Report", "Manual text"),
        file_name="sentiment_text_report.pdf",
        mime="application/pdf",
        use_container_width=True,
    )

if result_mode == "csv" and isinstance(result_df, pd.DataFrame) and not result_df.empty:
    source_name = st.session_state.get("csv_source_name", "Uploaded CSV")
    render_summary_metrics(result_df)
    st.dataframe(result_df, use_container_width=True)

    chart_col_1, chart_col_2 = st.columns(2)
    chart_col_1.plotly_chart(distribution_chart(result_df), use_container_width=True)
    chart_col_2.plotly_chart(average_score_chart(result_df), use_container_width=True)

    col_csv, col_pdf = st.columns(2)
    col_csv.download_button(
        "Download analyzed CSV",
        data=dataframe_to_csv_bytes(result_df),
        file_name="sentiment_csv_results.csv",
        mime="text/csv",
        use_container_width=True,
    )
    col_pdf.download_button(
        "Download PDF report",
        data=build_pdf_report(result_df.to_dict("records"), "CSV Sentiment Report", source_name),
        file_name="sentiment_csv_report.pdf",
        mime="application/pdf",
        use_container_width=True,
    )
