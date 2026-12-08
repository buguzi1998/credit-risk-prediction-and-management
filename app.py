"""Streamlit dashboard for the Credit Risk Prediction and Management Tool.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from credit_risk import (ConfigurationError, CreditRiskError, CreditRiskPipeline, LoaderFactory,
                         ReportGenerator, RiskClassifier)
from credit_risk import plots
from credit_risk.config import BILL_COLS, PAY_AMT_COLS, PAY_COLS, RISK_LEVELS
from credit_risk.logging_config import setup_logging

DEFAULT_DATA = Path(__file__).parent / "data" / "default_of_credit_card_clients.xls"
EDUCATION_LABELS = {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"}
PRESETS: Dict[str, dict] = {
    "Typical customer": dict(limit=150_000, edu=2, pay=[0, 0, 0, 0, 0, 0],
                             bill=[40_000, 38_000, 36_000, 35_000, 33_000, 30_000], paid=[2_500] * 6),
    "Reliable payer": dict(limit=300_000, edu=1, pay=[-1, -1, -1, -1, -1, -1],
                           bill=[20_000, 18_000, 22_000, 19_000, 21_000, 20_000], paid=[20_000, 18_000, 22_000, 19_000, 21_000, 20_000]),
    "Struggling borrower": dict(limit=50_000, edu=3, pay=[3, 2, 2, 2, 2, 0],
                                bill=[49_000, 48_500, 47_000, 46_000, 45_000, 42_000], paid=[0, 0, 1_000, 0, 1_500, 2_000]),
}


@st.cache_resource(show_spinner="Training and calibrating the four models (about 30 seconds)...")
def train_pipeline(path: str, signature: str, method: str, tune: bool) -> CreditRiskPipeline:
    """Cached training; ``signature`` changes whenever the data source changes."""
    pipeline = CreditRiskPipeline(calibration_method=method, tune=tune)
    pipeline.run_from_file(path)
    return pipeline


class DashboardApp:
    """Builds the page: sidebar controls plus five tabs."""

    def __init__(self) -> None:
        self._pipeline: Optional[CreditRiskPipeline] = None
        self._classifier: Optional[RiskClassifier] = None
        self._scores: Optional[pd.DataFrame] = None   # portfolio shown in the Portfolio tab

    # --------------------------------------------------------------- main flow
    def run(self) -> None:
        st.set_page_config(page_title="Credit Risk Tool", page_icon="📊", layout="wide")
        st.title("Credit Risk Prediction and Management Tool")
        st.caption("Estimates the probability of default, assigns Low / Medium / High risk and explains each score. "
                   "It supports credit officers and never replaces their decision.")
        try:
            data_path, signature, method, tune = self._sidebar_data()
            self._pipeline = train_pipeline(data_path, signature, method, tune)
            self._classifier = self._sidebar_thresholds(signature)
            self._scores = self._sidebar_portfolio()
        except CreditRiskError as exc:
            st.error(f"{exc}")
            st.stop()

        tabs = st.tabs(["Overview", "Portfolio", "Model quality", "Score an applicant", "Reports and audit"])
        with tabs[0]:
            self._overview()
        with tabs[1]:
            self._portfolio()
        with tabs[2]:
            self._model_quality()
        with tabs[3]:
            self._applicant()
        with tabs[4]:
            self._reports()

    # ----------------------------------------------------------------- sidebar
    def _sidebar_data(self):
        st.sidebar.header("1. Data and models")
        source = st.sidebar.radio("Training data", ["Bundled UCI credit card dataset", "Upload my own file"])
        if source.startswith("Upload"):
            up = st.sidebar.file_uploader("CSV or Excel with borrower data and the default label", type=["csv", "xls", "xlsx"])
            if up is None:
                st.info("Upload a training file in the sidebar, or switch back to the bundled dataset.")
                st.stop()
            tmp = Path(tempfile.gettempdir()) / f"upload_{up.name}"
            tmp.write_bytes(up.getvalue())
            path, signature = str(tmp), f"{up.name}-{up.size}"
        else:
            path, signature = str(DEFAULT_DATA), "bundled"
        method = st.sidebar.selectbox("Probability calibration", ["isotonic", "platt"])
        tune = st.sidebar.checkbox("Tune hyperparameters (slower)", value=False)
        return path, signature, method, tune

    def _sidebar_thresholds(self, signature: str) -> RiskClassifier:
        res = self._pipeline.results
        st.sidebar.header("2. Risk thresholds")
        t1 = st.sidebar.slider("Low / Medium boundary (t1)", 0.01, 0.90, float(res.t1), 0.01, key=f"t1-{signature}")
        t2 = st.sidebar.slider("Medium / High boundary (t2)", 0.02, 0.95, float(res.t2), 0.01, key=f"t2-{signature}")
        try:
            clf = RiskClassifier(t1, t2)
        except ConfigurationError as exc:
            st.sidebar.error(str(exc))
            st.stop()
        st.sidebar.caption(f"Suggested from validation data: t1 = {res.t1:.2f}, t2 = {res.t2:.2f}.")
        return clf

    def _sidebar_portfolio(self) -> pd.DataFrame:
        res = self._pipeline.results
        st.sidebar.header("3. Portfolio to view")
        choice = st.sidebar.radio("Borrowers", ["Held-out test set", "Score a new batch"])
        if choice == "Held-out test set":
            scores = res.test_scores.copy()
            scores["risk_category"] = self._classifier.classify(scores["PD"])
            scores["review_required"] = RiskClassifier.requires_review(scores["risk_category"])
            return scores
        up = st.sidebar.file_uploader("Batch to score (label not needed)", type=["csv", "xls", "xlsx"], key="batch")
        if up is None:
            st.sidebar.info("Upload a batch file to score it.")
            return res.test_scores.assign(
                risk_category=self._classifier.classify(res.test_scores["PD"]),
                review_required=RiskClassifier.requires_review(self._classifier.classify(res.test_scores["PD"])))
        tmp = Path(tempfile.gettempdir()) / f"batch_{up.name}"
        tmp.write_bytes(up.getvalue())
        scores = self._pipeline.score(LoaderFactory.load(tmp), self._classifier)
        rep = self._pipeline.last_validation
        if rep and rep.n_rejected:
            st.sidebar.warning(rep.summary())
        return scores

    # -------------------------------------------------------------------- tabs
    def _overview(self) -> None:
        res, pipe = self._pipeline.results, self._pipeline
        best = res.evaluations[res.best_model]
        c = st.columns(4)
        c[0].metric("Records validated", f"{res.validation.n_valid:,}")
        c[1].metric("Selected model", res.best_model)
        c[2].metric("Test ROC-AUC", f"{best.metrics['ROC-AUC']:.3f}")
        c[3].metric("Test PR-AUC", f"{best.metrics['PR-AUC']:.3f}")
        st.subheader("How it works")
        st.markdown(
            "1. **Validate** the data (schema, ranges, duplicates) and log rejected rows.\n"
            "2. **Preprocess**: clean codes, build ratio features, scale, encode. Sex, age and marital status are *not* used as predictors.\n"
            "3. **Train** four models: logistic regression (scorecard baseline), decision tree, random forest, gradient boosting.\n"
            "4. **Calibrate** probabilities on a validation set, then choose the model and thresholds there. The test set is used once.\n"
            "5. **Classify** into Low / Medium / High and route Medium and High cases to an officer with an explanation.")
        left, right = st.columns(2)
        with left:
            st.markdown("**Data split**")
            st.dataframe(pd.DataFrame({"Set": list(res.split_sizes), "Records": list(res.split_sizes.values())}), hide_index=True)
        with right:
            st.markdown("**Validation**")
            st.write(res.validation.summary())
            st.write(f"Overall default rate in the data: **{res.base_rate:.1%}**")
        st.info("Data note: the bundled dataset is public credit card data from Taiwan. Results validate the method; "
                "they do not describe any Ugandan lender's portfolio.")

    def _portfolio(self) -> None:
        scores = self._scores
        st.subheader("Portfolio overview")
        f1, f2 = st.columns(2)
        edu_options = sorted({EDUCATION_LABELS.get(int(e), "Other") for e in scores["EDUCATION"]}) if "EDUCATION" in scores else []
        chosen = f1.multiselect("Filter by education", edu_options, default=edu_options) if edu_options else []
        view = scores
        if chosen:
            view = view[view["EDUCATION"].map(lambda e: EDUCATION_LABELS.get(int(e), "Other")).isin(chosen)]
        if "LIMIT_BAL" in view and not view.empty:
            lo, hi = int(view["LIMIT_BAL"].min()), int(view["LIMIT_BAL"].max())
            if lo < hi:
                rng = f2.slider("Filter by credit limit", lo, hi, (lo, hi), step=max(1, (hi - lo) // 100))
                view = view[view["LIMIT_BAL"].between(*rng)]
        if view.empty:
            st.warning("No borrowers match the filters.")
            self._scores_view = view
            return
        self._scores_view = view

        counts = view["risk_category"].astype(str).value_counts().reindex(list(RISK_LEVELS), fill_value=0)
        m = st.columns(4)
        m[0].metric("Loans scored", f"{len(view):,}")
        m[1].metric("Average PD", f"{view['PD'].mean():.1%}")
        m[2].metric("High risk", f"{counts['High'] / len(view):.1%}")
        m[3].metric("Mandatory review (High)", f"{int(counts['High']):,}")
        if "actual_default" in view:
            st.caption(f"Observed default rate in this view: {view['actual_default'].mean():.1%} "
                       f"(known because these are held-out test records).")
        a, b = st.columns(2)
        with a:
            self._show(plots.plot_risk_distribution(view["risk_category"]))
        with b:
            self._show(plots.plot_pd_histogram(view["PD"], self._classifier.t1, self._classifier.t2))

        st.subheader("Review queue (High risk, highest PD first)")
        queue = view[view["risk_category"].astype(str) == "High"].sort_values("PD", ascending=False)
        shown = queue.head(50).copy()
        shown["PD"] = shown["PD"].map("{:.1%}".format)
        shown["risk_category"] = shown["risk_category"].astype(str)
        st.dataframe(shown.drop(columns=["review_required"], errors="ignore"), hide_index=True)
        self._decision_form(queue)

    def _decision_form(self, queue: pd.DataFrame) -> None:
        st.markdown("**Record an officer decision**")
        if queue.empty or "ID" not in queue:
            st.caption("No identified high-risk cases to decide on.")
            return
        with st.form("decision"):
            case = st.selectbox("Case ID", queue["ID"].head(50).tolist())
            decision = st.radio("Decision", ["Decline", "Refer for more information", "Override: approve"], horizontal=True)
            reason = st.text_input("Reason (required for an override)")
            if st.form_submit_button("Save decision"):
                try:
                    self._pipeline.audit.record_decision(str(case), "High", decision, reason)
                    st.success(f"Decision saved for case {case}.")
                except ValueError as exc:
                    st.error(str(exc))

    def _model_quality(self) -> None:
        res = self._pipeline.results
        st.subheader("Model comparison on the untouched test set")
        st.dataframe(res.comparison, hide_index=True)
        st.caption(f"The model was chosen on the validation set by PR-AUC: **{res.best_model}** "
                   f"({res.validation_pr_auc[res.best_model]:.3f}). Accuracy is shown but not used to choose, "
                   "because defaulters are the minority class. Precision and recall use each model's F1-optimal threshold.")
        a, b = st.columns(2)
        with a:
            self._show(plots.plot_roc(res.evaluations))
        with b:
            self._show(plots.plot_pr(res.evaluations, res.base_rate))
        c, d = st.columns(2)
        with c:
            self._show(plots.plot_calibration(res.evaluations))
        with d:
            self._show(plots.plot_cost_curve(res.cost_curve, self._classifier.t1, self._classifier.t2))
        e, f = st.columns(2)
        with e:
            self._show(plots.plot_confusion(res.evaluations[res.best_model]))
        with f:
            self._show(plots.plot_importance(res.importance))

    def _applicant(self) -> None:
        st.subheader("Score one applicant")
        preset_name = st.selectbox("Start from an example", list(PRESETS))
        p = PRESETS[preset_name]
        key = preset_name.replace(" ", "_")
        with st.form("applicant"):
            c1, c2 = st.columns(2)
            limit = c1.number_input("Credit limit", 1_000, 10_000_000, p["limit"], 1_000, key=f"lim_{key}")
            edu = c2.selectbox("Education", list(EDUCATION_LABELS), index=list(EDUCATION_LABELS).index(p["edu"]),
                               format_func=EDUCATION_LABELS.get, key=f"edu_{key}")
            st.markdown("**Repayment status per month** (-2/-1 = paid early or on time, 0 = revolving, 1 to 9 = months late). Month 1 is the latest.")
            cols = st.columns(6)
            pays = [cols[i].number_input(f"Month {i + 1}", -2, 9, p["pay"][i], key=f"pay{i}_{key}") for i in range(6)]
            st.markdown("**Bill amount per month**")
            cols = st.columns(6)
            bills = [cols[i].number_input(f"Month {i + 1}", -500_000, 5_000_000, p["bill"][i], 500, key=f"bill{i}_{key}") for i in range(6)]
            st.markdown("**Payment made per month**")
            cols = st.columns(6)
            paid = [cols[i].number_input(f"Month {i + 1}", 0, 5_000_000, p["paid"][i], 500, key=f"paid{i}_{key}") for i in range(6)]
            submitted = st.form_submit_button("Score applicant")
        st.caption("Sex, age and marital status are not asked for: they are not used by the model.")

        if submitted:
            applicant = {"LIMIT_BAL": limit, "EDUCATION": edu}
            applicant.update(dict(zip(PAY_COLS, pays)))
            applicant.update(dict(zip(BILL_COLS, bills)))
            applicant.update(dict(zip(PAY_AMT_COLS, paid)))
            try:
                st.session_state["applicant_result"] = self._pipeline.score_one(applicant, self._classifier)
            except CreditRiskError as exc:
                st.error(str(exc))
        result = st.session_state.get("applicant_result")
        if result:
            colour = {"Low": "green", "Medium": "orange", "High": "red"}[result["category"]]
            m = st.columns(3)
            m[0].metric("Probability of default", f"{result['pd']:.1%}")
            m[1].markdown(f"**Risk category**<br><span style='font-size:2rem;color:{colour}'>{result['category']}</span>", unsafe_allow_html=True)
            m[2].metric("Officer review", "Required" if result["review_required"] else "Normal process")
            left, right = st.columns(2)
            with left:
                self._show(plots.plot_explanation(result["explanation"]))
            with right:
                table = result["explanation"].copy()
                table["effect"] = table["effect"].map("{:+.1%}".format)
                st.dataframe(table.rename(columns={"feature": "Factor", "effect": "Effect on PD", "direction": ""}), hide_index=True)
            st.caption("Each effect is the change in default probability caused by that factor compared with a typical borrower.")

    def _reports(self) -> None:
        st.subheader("Reports")
        view = getattr(self, "_scores_view", self._scores)
        if view is None or view.empty:
            st.warning("There are no scores to export for the current filters.")
        else:
            export = view.copy()
            export["risk_category"] = export["risk_category"].astype(str)
            c1, c2 = st.columns(2)
            c1.download_button("Download scores (CSV)", ReportGenerator.scores_csv(export), "credit_risk_scores.csv", "text/csv")
            if c2.button("Prepare PDF summary"):
                try:
                    st.session_state["pdf"] = ReportGenerator().summary_pdf(
                        export, self._pipeline.best_model_name, self._classifier.t1, self._classifier.t2,
                        self._pipeline.results.comparison)
                except CreditRiskError as exc:
                    st.error(str(exc))
            if "pdf" in st.session_state:
                c2.download_button("Download PDF report", st.session_state["pdf"], "credit_risk_report.pdf", "application/pdf")
        st.subheader("Audit log")
        log = self._pipeline.audit.to_frame()
        st.dataframe(log.iloc[::-1] if not log.empty else log, hide_index=True)

    @staticmethod
    def _show(fig) -> None:
        st.pyplot(fig)
        plt.close(fig)


if True:  # Streamlit executes this file as a script on every interaction
    setup_logging(logging.INFO)
    DashboardApp().run()
