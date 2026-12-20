from io import BytesIO
import re
from textwrap import wrap

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from src.api.api import analyze_sentiment

try:
    import arabic_reshaper
    from bidi.algorithm import get_display
except ImportError:
    arabic_reshaper = None
    get_display = None


LABELS = ["negative", "neutral", "positive"]
COLORS = {
    "negative": "#dc2626",
    "neutral": "#d97706",
    "positive": "#059669",
}


def rgb(hex_color: str) -> tuple[int, int, int]:
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))


def pdf_text(text: str) -> str:
    text = str(text)
    if re.search(r"[\u0600-\u06FF]", text) and arabic_reshaper and get_display:
        return get_display(arabic_reshaper.reshape(text))
    return text


def contains_arabic(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", str(text)))


def font(size: int, bold: bool = False):
    path = "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def analyze_text_record(text: str) -> dict:
    result = analyze_sentiment(text)
    scores = {label: float(result.get("scores", {}).get(label, 0.0)) for label in LABELS}
    sentiment = str(result.get("sentiment", "neutral")).lower()
    confidence = scores.get(sentiment, max(scores.values()) if scores else 0.0)
    return {
        "text": text,
        "sentiment": sentiment,
        "confidence": round(confidence, 4),
        **{label: round(scores[label], 4) for label in LABELS},
    }


def read_csv_bytes(content: bytes) -> pd.DataFrame:
    try:
        return pd.read_csv(BytesIO(content))
    except UnicodeDecodeError:
        return pd.read_csv(BytesIO(content), encoding="latin1")


def choose_text_column(df: pd.DataFrame, text_column: str | None) -> str:
    if text_column:
        if text_column not in df.columns:
            raise ValueError(f"Column '{text_column}' was not found in the CSV.")
        return text_column

    text_like = [
        column
        for column in df.columns
        if pd.api.types.is_string_dtype(df[column]) or df[column].dtype == object
    ]
    if not text_like:
        raise ValueError("No text-like column was found. Pass text_column explicitly.")
    return text_like[0]


def analyze_csv_content(content: bytes, text_column: str | None = None) -> pd.DataFrame:
    df = read_csv_bytes(content)
    column = choose_text_column(df, text_column)
    records = []
    for index, row in df.iterrows():
        text = str(row[column]).strip()
        if text:
            analysis = analyze_text_record(text)
            # Merge original row values
            for col in df.columns:
                if col not in analysis:
                    analysis[col] = row[col]
            records.append(analysis)
    return pd.DataFrame(records)


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def wrapped(draw: ImageDraw.ImageDraw, text: str, xy: tuple[int, int], width: int, text_font, fill=(15, 23, 42)) -> int:
    x, y = xy
    for line in wrap(str(text).replace("\n", " "), width=width):
        prepared = pdf_text(line)
        line_x = x
        if contains_arabic(line):
            box_width = width * max(9, int(text_font.size * 0.62))
            line_x = x + box_width - int(draw.textlength(prepared, font=text_font))
        draw.text((line_x, y), prepared, font=text_font, fill=fill)
        y += text_font.size + 8
    return y


def draw_kpis(draw: ImageDraw.ImageDraw, df: pd.DataFrame) -> None:
    counts = df["sentiment"].value_counts().reindex(LABELS, fill_value=0)
    total = len(df)
    avg_conf = float(df["confidence"].mean()) if total else 0
    dominant = counts.idxmax() if total else "neutral"
    values = [("Rows", str(total)), ("Dominant", dominant.title()), ("Avg confidence", f"{avg_conf:.1%}")]
    x = 70
    for label, value in values:
        draw.rounded_rectangle((x, 200, x + 330, 325), radius=18, fill=(248, 250, 252), outline=(226, 232, 240), width=2)
        draw.text((x + 24, 222), label, font=font(20), fill=(71, 85, 105))
        draw.text((x + 24, 264), value, font=font(31, True), fill=(15, 23, 42))
        x += 375


def draw_bar(draw: ImageDraw.ImageDraw, origin: tuple[int, int], title: str, values: dict, max_value: float = 1.0) -> None:
    x, y = origin
    draw.text((x, y), title, font=font(30, True), fill=(15, 23, 42))
    bottom = y + 340
    bar_w = 112
    gap = 70
    for tick in range(0, 5):
        gy = bottom - int((tick / 4) * 245)
        draw.line((x + 20, gy, x + 520, gy), fill=(235, 238, 244), width=1)
    draw.line((x + 20, bottom, x + 520, bottom), fill=(148, 163, 184), width=3)
    for index, label in enumerate(LABELS):
        value = float(values.get(label, 0))
        h = int((value / max(max_value, 1e-6)) * 245)
        bx = x + 45 + index * (bar_w + gap)
        draw.rounded_rectangle((bx, bottom - 245, bx + bar_w, bottom), radius=12, fill=(248, 250, 252))
        draw.rounded_rectangle((bx, bottom - h, bx + bar_w, bottom), radius=12, fill=rgb(COLORS[label]))
        display = f"{value:.0%}" if max_value <= 1.0 else str(int(value))
        draw.text((bx, bottom - h - 32), display, font=font(20), fill=(15, 23, 42))
        draw.text((bx, bottom + 14), label.title(), font=font(20), fill=(71, 85, 105))


def draw_pie_or_donut(draw: ImageDraw.ImageDraw, center: tuple[int, int], title: str, counts: dict, donut: bool) -> None:
    x, y = center
    radius = 145
    total = sum(int(counts.get(label, 0)) for label in LABELS)
    draw.text((x - radius, y - radius - 55), title, font=font(30, True), fill=(15, 23, 42))
    start = -90
    for label in LABELS:
        value = int(counts.get(label, 0))
        extent = 360 * value / total if total else 0
        draw.pieslice((x - radius, y - radius, x + radius, y + radius), start, start + extent, fill=rgb(COLORS[label]), outline="white", width=3)
        start += extent
    if donut:
        inner = 82
        draw.ellipse((x - inner, y - inner, x + inner, y + inner), fill="white")
        draw.text((x - 35, y - 15), str(total), font=font(30, True), fill=(15, 23, 42))
    ly = y - 90
    for label in LABELS:
        draw.rounded_rectangle((x + radius + 40, ly, x + radius + 64, ly + 24), radius=5, fill=rgb(COLORS[label]))
        share = int(counts.get(label, 0)) / total if total else 0
        draw.text((x + radius + 78, ly - 2), f"{label.title()} {share:.0%}", font=font(20), fill=(15, 23, 42))
        ly += 48


def word_counts(texts: list[str]) -> dict:
    stop = {
        # English
        "the", "and", "with", "this", "that", "from", "very", "for", "are", "was", "were", "you", "your", "this", "these", "those",
        "have", "has", "had", "but", "not", "they", "them", "their", "our", "your", "about", "been", "would", "could", "should",
        # Arabic
        "هذا", "هذه", "على", "من", "في", "جدا", "كان", "كانت", "التي", "الذي", "الذين", "أنا", "نحن", "هو", "هي", "هم", "أو", "أم", "مع",
        "عن", "إلى", "هناك", "لقد", "بين", "كل", "بعد", "قبل", "عند", "ثم", "إن", "أن", "لكن", "لذلك", "عن", "منذ", "حتى", "فقط",
        # French
        "les", "des", "une", "est", "dans", "pour", "avec", "pas", "tres", "très", "elle", "elles", "ils", "ce", "cet", "cette", "ces",
        "qui", "que", "quoi", "dont", "ou", "où", "par", "sur", "sous", "dans", "avec", "sans", "mais", "donc", "car", "nous", "vous",
    }
    counts = {}
    for text in texts:
        for word in re.findall(r"[\w\u0600-\u06FF']+", str(text).lower()):
            if len(word) < 3 or word in stop:
                continue
            counts[word] = counts.get(word, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: item[1], reverse=True)[:24])


def draw_word_cloud(draw: ImageDraw.ImageDraw, origin: tuple[int, int], counts: dict) -> None:
    x, y = origin
    draw.text((x, y), "Word Cloud", font=font(30, True), fill=(15, 23, 42))
    if not counts:
        draw.text((x, y + 70), "No words available.", font=font(20), fill=(100, 116, 139))
        return
    max_count = max(counts.values())
    cx, cy, row_h = x, y + 70, 0
    palette = [(30, 58, 138), (124, 58, 237), (5, 150, 105), (217, 119, 6), (220, 38, 38)]
    for index, (word, count) in enumerate(counts.items()):
        size = int(20 + (count / max_count) * 24)
        text_font = font(size, index < 8)
        prepared = pdf_text(word)
        w = int(draw.textlength(prepared, font=text_font))
        if cx + w > x + 520:
            cx, cy, row_h = x, cy + row_h + 18, 0
        draw.text((cx, cy), prepared, font=text_font, fill=palette[index % len(palette)])
        cx += w + 22
        row_h = max(row_h, size)


def draw_line_area(draw: ImageDraw.ImageDraw, origin: tuple[int, int], title: str, values: list[float], area: bool) -> None:
    x, y = origin
    w, h = 1020, 330
    draw.text((x, y), title, font=font(30, True), fill=(15, 23, 42))
    values = values[:40] if values else []
    if len(values) == 1:
        values = values * 2
    left, top, bottom = x + 35, y + 70, y + h
    for tick in range(0, 5):
        gy = bottom - int((tick / 4) * (h - 90))
        draw.line((left, gy, left + w, gy), fill=(235, 238, 244), width=1)
    draw.line((left, top, left, bottom, left + w, bottom), fill=(148, 163, 184), width=3)
    if not values:
        return
    max_v = max(max(values), 1.0)
    pts = []
    for i, value in enumerate(values):
        px = left + int((i / (len(values) - 1)) * w)
        py = bottom - int((value / max_v) * (h - 90))
        pts.append((px, py))
    color = (30, 58, 138) if not area else (5, 150, 105)
    if area:
        draw.polygon([(pts[0][0], bottom), *pts, (pts[-1][0], bottom)], fill=(196, 235, 215))
    draw.line(pts, fill=color, width=5)
    for px, py in pts:
        draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=color)


def draw_matrix(draw: ImageDraw.ImageDraw, origin: tuple[int, int], df: pd.DataFrame) -> None:
    x, y = origin
    
    # Check if a ground truth column exists (case-insensitive)
    gt_col = None
    for col in df.columns:
        if str(col).lower() in ("ground_truth", "groundtruth", "actual", "label", "target"):
            gt_col = col
            break

    title = "Confusion Matrix" if gt_col else "Confidence Matrix"
    draw.text((x, y), title, font=font(30, True), fill=(15, 23, 42))
    
    cell = 76
    y0 = y + 76
    
    for col_idx, label in enumerate(LABELS):
        draw.text((x + 160 + col_idx * cell, y0 - 32), label[:3].title(), font=font(18, True), fill=(71, 85, 105))
        
    for row_idx, actual_label in enumerate(LABELS):
        draw.text((x, y0 + row_idx * cell + 22), actual_label.title(), font=font(18, True), fill=(71, 85, 105))
        
        if gt_col:
            actual_subset = df[df[gt_col].astype(str).str.lower() == actual_label]
            total_actual = len(actual_subset)
        else:
            actual_subset = df[df["sentiment"] == actual_label]
            total_actual = len(actual_subset)
            
        for col_idx, pred_label in enumerate(LABELS):
            if gt_col:
                correct_count = len(actual_subset[actual_subset["sentiment"] == pred_label])
                value = (correct_count / total_actual) if total_actual > 0 else 0.0
            else:
                value = float(actual_subset[pred_label].mean()) if not actual_subset.empty else 0.0
                
            intensity = int(245 - value * 120)
            draw.rounded_rectangle(
                (x + 155 + col_idx * cell, y0 + row_idx * cell, x + 155 + col_idx * cell + 66, y0 + row_idx * cell + 66),
                radius=10,
                fill=(intensity, min(255, intensity + 8), 255),
                outline=(148, 163, 184),
            )
            draw.text((x + 168 + col_idx * cell, y0 + row_idx * cell + 22), f"{value:.0%}", font=font(17), fill=(15, 23, 42))


def add_full_result_pages(pages: list[Image.Image], df: pd.DataFrame, title: str, source_name: str) -> None:
    if df.empty:
        return

    page = None
    draw = None
    y = 0
    body_font = font(21)
    meta_font = font(19, True)

    def new_page(page_number: int) -> tuple[Image.Image, ImageDraw.ImageDraw, int]:
        result_page = Image.new("RGB", (1240, 1754), "white")
        result_draw = ImageDraw.Draw(result_page)
        result_draw.rectangle((0, 0, 1240, 155), fill=(15, 23, 42))
        result_draw.text((70, 46), "Full Results", font=font(46, True), fill="white")
        result_draw.text((70, 108), pdf_text(f"{title} - {source_name} - Page {page_number}"), font=font(19), fill=(226, 232, 240))
        return result_page, result_draw, 220

    page_number = 1
    for index, row in df.iterrows():
        if page is None:
            page, draw, y = new_page(page_number)

        text = str(row.get("text", ""))
        wrapped_lines = wrap(text.replace("\n", " "), width=82) or [""]
        row_height = 72 + len(wrapped_lines) * (body_font.size + 8)

        if y + row_height > 1640:
            pages.append(page)
            page_number += 1
            page, draw, y = new_page(page_number)

        sentiment = str(row.get("sentiment", "neutral")).lower()
        confidence = float(row.get("confidence", 0.0))
        draw.rounded_rectangle((70, y - 18, 1170, y + row_height - 24), radius=18, fill=(248, 250, 252), outline=(226, 232, 240), width=2)
        draw.text(
            (95, y),
            f"#{index + 1}  {sentiment.title()}  {confidence:.1%}",
            font=meta_font,
            fill=rgb(COLORS.get(sentiment, "#64748b")),
        )
        text_y = y + 42
        for line in wrapped_lines:
            prepared = pdf_text(line)
            line_x = 95
            if contains_arabic(line):
                line_x = 1095 - int(draw.textlength(prepared, font=body_font))
            draw.text((line_x, text_y), prepared, font=body_font, fill=(15, 23, 42))
            text_y += body_font.size + 8
        y += row_height + 18

    if page is not None:
        pages.append(page)


def polished_pages(pages: list[Image.Image], scale: int = 2) -> list[Image.Image]:
    if scale <= 1:
        return pages
    return [
        page.resize((page.width * scale, page.height * scale), Image.Resampling.LANCZOS)
        for page in pages
    ]


def build_pdf_report(records: list[dict], title: str, source_name: str) -> bytes:
    df = pd.DataFrame(records)
    counts = df["sentiment"].value_counts().reindex(LABELS, fill_value=0)
    count_values = {label: int(counts[label]) for label in LABELS}
    avg_scores = df[LABELS].mean().reindex(LABELS, fill_value=0).to_dict()
    pages = []

    page1 = Image.new("RGB", (1240, 1754), "white")
    d = ImageDraw.Draw(page1)
    d.rectangle((0, 0, 1240, 155), fill=(15, 23, 42))
    d.text((70, 46), title, font=font(46, True), fill="white")
    d.text((70, 108), pdf_text(f"Source: {source_name}"), font=font(19), fill=(226, 232, 240))
    draw_kpis(d, df)
    draw_bar(d, (70, 390), "Bar Chart", count_values, max(max(count_values.values()), 1))
    draw_pie_or_donut(d, (810, 520), "Donut Chart", count_values, donut=True)
    d.text((70, 840), "Sample Results", font=font(30, True), fill=(15, 23, 42))
    y = 900
    for index, row in df.head(8).iterrows():
        d.text((70, y), str(index + 1), font=font(18), fill=(100, 116, 139))
        d.text((125, y), str(row["sentiment"]).title(), font=font(18, True), fill=rgb(COLORS.get(row["sentiment"], "#64748b")))
        wrapped(d, str(row["text"])[:220], (310, y), 76, font(18), fill=(15, 23, 42))
        y += 88
    pages.append(page1)

    page2 = Image.new("RGB", (1240, 1754), "white")
    d = ImageDraw.Draw(page2)
    d.rectangle((0, 0, 1240, 155), fill=(15, 23, 42))
    d.text((70, 46), "Dashboard Layout", font=font(46, True), fill="white")
    draw_pie_or_donut(d, (275, 420), "Pie Chart", count_values, donut=False)
    draw_bar(d, (650, 250), "Average Scores", avg_scores, 1.0)
    draw_word_cloud(d, (70, 770), word_counts(df["text"].tolist()))
    draw_matrix(d, (700, 770), df)
    pages.append(page2)

    page3 = Image.new("RGB", (1240, 1754), "white")
    d = ImageDraw.Draw(page3)
    d.rectangle((0, 0, 1240, 155), fill=(15, 23, 42))
    d.text((70, 46), "Trend Charts", font=font(46, True), fill="white")
    draw_line_area(d, (70, 240), "Line Chart - Confidence Trend", df["confidence"].astype(float).tolist(), area=False)
    positive_share = []
    positive_count = 0
    for index, sentiment in enumerate(df["sentiment"].tolist(), start=1):
        if sentiment == "positive":
            positive_count += 1
        positive_share.append(positive_count / index)
    draw_line_area(d, (70, 790), "Area Chart - Cumulative Positive Share", positive_share, area=True)
    pages.append(page3)

    add_full_result_pages(pages, df, title, source_name)

    pages = polished_pages(pages, scale=2)
    buffer = BytesIO()
    pages[0].save(buffer, format="PDF", resolution=200.0, save_all=True, append_images=pages[1:])
    return buffer.getvalue()
