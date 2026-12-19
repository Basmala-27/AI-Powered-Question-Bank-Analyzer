from __future__ import annotations

import html
import io
from datetime import datetime
from typing import List

import pandas as pd


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def dataframe_to_excel_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="CleanedData")
    buf.seek(0)
    return buf.getvalue()


def generate_pdf_report(markdown_report: str) -> bytes:
    """Render the analysis summary as a downloadable PDF."""
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
    from xml.sax.saxutils import escape

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, rightMargin=0.7 * inch, leftMargin=0.7 * inch,
                            topMargin=0.7 * inch, bottomMargin=0.7 * inch)
    styles = getSampleStyleSheet()
    styles["BodyText"].textColor = colors.HexColor("#24364B")
    story = []
    for line in markdown_report.splitlines():
        if not line.strip():
            story.append(Spacer(1, 6))
            continue
        style = styles["Heading2"] if line.startswith("#") else styles["BodyText"]
        text = line.lstrip("# ").replace("**", "")
        story.append(Paragraph(escape(text), style))
    doc.build(story)
    return buf.getvalue()


def generate_markdown_report(
    dataset_name: str,
    raw_shape: tuple[int, int],
    clean_shape: tuple[int, int],
    quality_score: float,
    cleaning_logs: List[str],
    numeric_stats: pd.DataFrame,
    ml_metrics: pd.DataFrame | None = None,
    best_model_name: str | None = None,
) -> str:
    lines = [
        "# Smart Question Bank & Data Analysis Report",
        f"- **Dataset:** {dataset_name}",
        f"- **Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Original Shape:** {raw_shape[0]:,} rows x {raw_shape[1]} columns",
        f"- **Cleaned Shape:** {clean_shape[0]:,} rows x {clean_shape[1]} columns",
        f"- **Data Quality Score:** {quality_score} / 100",
        "",
        "## Cleaning Operations Applied",
    ]
    for item in cleaning_logs or ["No manual cleaning changes logged."]:
        lines.append(f"- {item}")

    if not numeric_stats.empty:
        lines.extend(["", "## Numeric Summary Statistics", "", numeric_stats.to_markdown(index=False)])

    if ml_metrics is not None and not ml_metrics.empty:
        lines.extend([
            "",
            "## Machine Learning & Ensemble Model Comparison",
            f"**Best Performing Model:** {best_model_name or ml_metrics.iloc[0, 0]}",
            "",
            ml_metrics.to_markdown(index=False),
        ])

    return "\n".join(lines)


def generate_html_report(
    dataset_name: str,
    raw_shape: tuple[int, int],
    clean_shape: tuple[int, int],
    quality_score: float,
    cleaning_logs: List[str],
    numeric_stats: pd.DataFrame,
    ml_metrics: pd.DataFrame | None = None,
    best_model_name: str | None = None,
) -> bytes:
    logs_html = "".join(f"<li>{html.escape(x)}</li>" for x in (cleaning_logs or ["No cleaning actions logged."]))
    num_html = numeric_stats.to_html(index=False, classes="tbl") if not numeric_stats.empty else "<p>No numeric columns.</p>"
    ml_html = ml_metrics.to_html(index=False, classes="tbl") if ml_metrics is not None and not ml_metrics.empty else "<p>No models trained yet.</p>"

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Analysis Report - {html.escape(dataset_name)}</title>
<style>
  body {{ font-family: Segoe UI, Arial, sans-serif; margin: 36px; color: #1f2937; }}
  h1, h2 {{ color: #111827; border-bottom: 1px solid #e5e7eb; padding-bottom: 6px; }}
  .kpi {{ display: flex; gap: 18px; margin: 16px 0; }}
  .card {{ background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 8px; padding: 12px 18px; }}
  .tbl {{ border-collapse: collapse; width: 100%; margin-top: 10px; font-size: 13px; }}
  .tbl th, .tbl td {{ border: 1px solid #cbd5e1; padding: 6px 10px; text-align: left; }}
  .tbl th {{ background: #f1f5f9; }}
</style>
</head>
<body>
  <h1>Smart Question Bank &amp; Data Analysis Report</h1>
  <p><strong>Dataset:</strong> {html.escape(dataset_name)} &nbsp;|&nbsp; <strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
  <div class="kpi">
    <div class="card"><strong>Raw Shape</strong><br>{raw_shape[0]:,} &times; {raw_shape[1]}</div>
    <div class="card"><strong>Cleaned Shape</strong><br>{clean_shape[0]:,} &times; {clean_shape[1]}</div>
    <div class="card"><strong>Quality Score</strong><br>{quality_score} / 100</div>
    <div class="card"><strong>Best Model</strong><br>{html.escape(best_model_name or 'N/A')}</div>
  </div>
  <h2>Data Cleaning Audit</h2>
  <ul>{logs_html}</ul>
  <h2>Numeric Statistics</h2>
  {num_html}
  <h2>Model &amp; Ensemble Evaluation</h2>
  {ml_html}
</body>
</html>"""
    return doc.encode("utf-8")
