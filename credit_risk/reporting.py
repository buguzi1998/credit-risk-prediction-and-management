"""Automated reports: CSV for analysis, PDF for credit committees."""
from __future__ import annotations

import io
from datetime import datetime
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd
from fpdf import FPDF

from .config import RISK_LEVELS
from .exceptions import InvalidDataError
from .plots import plot_risk_distribution


class ReportGenerator:
    """Builds downloadable reports from scored portfolio data."""

    @staticmethod
    def scores_csv(scores: pd.DataFrame) -> bytes:
        """Scores as CSV bytes."""
        if scores is None or scores.empty:
            raise InvalidDataError("There are no scores to export.")
        return scores.to_csv(index=False).encode("utf-8")

    @staticmethod
    def _latin1(text: str) -> str:
        """The built-in PDF fonts only support latin-1."""
        return str(text).encode("latin-1", "replace").decode("latin-1")

    def summary_pdf(self, scores: pd.DataFrame, model_name: str, t1: float, t2: float,
                    comparison: Optional[pd.DataFrame] = None, title: str = "Credit Risk Portfolio Report") -> bytes:
        """One-to-two page PDF: headline numbers, risk mix chart, model table, highest-risk cases."""
        if scores is None or scores.empty:
            raise InvalidDataError("There are no scores to report.")
        L = self._latin1
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, L(title), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(0, 6, L(f"Generated {datetime.now():%Y-%m-%d %H:%M}  |  Model: {model_name}  |  "
                         f"Thresholds: low < {t1:.2f} <= medium < {t2:.2f} <= high"),
                 new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)

        counts = scores["risk_category"].astype(str).value_counts().reindex(list(RISK_LEVELS), fill_value=0)
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 8, "Headline figures", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        for label, value in [("Loans scored", f"{len(scores):,}"),
                             ("Average default probability", f"{scores['PD'].mean():.1%}"),
                             ("High-risk share", f"{counts['High'] / len(scores):.1%}"),
                             ("Cases for officer review (medium + high)", f"{int(counts['Medium'] + counts['High']):,}")]:
            pdf.cell(95, 6, label)
            pdf.cell(0, 6, value, new_x="LMARGIN", new_y="NEXT")

        fig = plot_risk_distribution(scores["risk_category"])
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150)
        plt.close(fig)
        buf.seek(0)
        pdf.ln(2)
        pdf.image(buf, w=100)

        if comparison is not None and not comparison.empty:
            pdf.set_font("Helvetica", "B", 11)
            pdf.cell(0, 8, "Model comparison (held-out test set)", new_x="LMARGIN", new_y="NEXT")
            cols = ["Model", "ROC-AUC", "PR-AUC", "Brier", "Recall", "Precision"]
            widths = [52, 24, 24, 24, 24, 24]
            pdf.set_font("Helvetica", "B", 9)
            for c, w in zip(cols, widths):
                pdf.cell(w, 6, c, border=1)
            pdf.ln()
            pdf.set_font("Helvetica", "", 9)
            for _, row in comparison.iterrows():
                for c, w in zip(cols, widths):
                    pdf.cell(w, 6, L(row[c] if c == "Model" else f"{row[c]:.3f}"), border=1)
                pdf.ln()
            pdf.ln(2)

        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 8, "Highest-risk cases (top 15)", new_x="LMARGIN", new_y="NEXT")
        top = scores.sort_values("PD", ascending=False).head(15)
        id_col = "ID" if "ID" in top.columns else None
        pdf.set_font("Helvetica", "B", 9)
        for c, w in [("Case", 40), ("PD", 30), ("Category", 40)]:
            pdf.cell(w, 6, c, border=1)
        pdf.ln()
        pdf.set_font("Helvetica", "", 9)
        for idx, row in top.iterrows():
            pdf.cell(40, 6, L(row[id_col] if id_col else idx), border=1)
            pdf.cell(30, 6, f"{row['PD']:.1%}", border=1)
            pdf.cell(40, 6, L(row["risk_category"]), border=1)
            pdf.ln()
        pdf.ln(3)
        pdf.set_font("Helvetica", "I", 8)
        pdf.multi_cell(0, 4, "These categories support, and do not replace, human lending decisions. "
                             "Results are based on public data and validate the method, not a specific lender's portfolio.")
        return bytes(pdf.output())
