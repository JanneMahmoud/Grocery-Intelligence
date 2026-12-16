"""Machine Learning - model comparison, evaluation, error analysis and SHAP."""

import plotly.graph_objects as go
import streamlit as st

import utils
from utils import BRAND, FIGURES_DIR, OTHER_GREY, SEQUENTIAL, SERIES, html

utils.page_header("Machine Learning",
                  "Predicting which previously bought products will be in a customer's next order")
html('<div class="gold-rule"></div>')

meta_path = utils.MODELS_DIR / "model_metadata.json"
if not meta_path.exists():
    utils.stop_missing(meta_path)
meta = utils.load_json(str(meta_path))
test = meta["test_metrics"]

# ---------------------------------------------------------------------------
# Summary cards
# ---------------------------------------------------------------------------
cols = st.columns(6)
for col, (label, key, icon) in zip(cols, [
        ("F1-score", "f1", "check"), ("Precision", "precision", "star"), ("Recall", "recall", "repeat"),
        ("ROC-AUC", "roc_auc", "chart"), ("PR-AUC", "pr_auc", "chart"), ("Accuracy", "accuracy", "shield")]):
    col.markdown(utils.kpi_card(label, f"{test[key]:.3f}", icon, "test set"), unsafe_allow_html=True)
st.write("")
html(f'<div class="muted">Final model: <b>{meta["model_name"]}</b> ({meta["model_version"]}) · decision threshold '
     f'{meta["threshold"]:.3f} (best F1 on validation) · {meta["n_customers_sampled"]:,} sampled customers · '
     f'{meta["positive_rate"]:.1%} of candidates are positive. Accuracy is shown for completeness but is '
     f'misleading with imbalanced classes.</div>')
st.write("")

tabs = st.tabs(["Problem & Features", "Model Comparison", "Test Evaluation", "Error Analysis", "Explainability"])

# ---------------------------------------------------------------------------
with tabs[0]:
    col1, col2 = st.columns([1.1, 1])
    with col1, st.container(border=True):
        utils.section_title("Problem definition", "brain")
        st.markdown("""
- **Task:** binary classification on *(customer, product)* pairs.
- **Candidates:** every product the customer bought in earlier (prior) orders.
- **Label = 1** if that product appears in the customer's next order (the dataset's `train` orders).
- **Features:** customer habits, product popularity, the customer's history with the product,
  and the timing of the next order (day, hour, days since previous order).
- **No leakage:** products of the next order are used only for the label.
- **Split by customer** (70 / 15 / 15): no customer appears in two sets.
- **Limitation:** products the customer never bought cannot be predicted (no cold start).
""")
        for i, f in enumerate(meta.get("ml_findings", []), 1):
            html(f'<div class="muted">{i}. {f}</div>')
    with col2, st.container(border=True):
        utils.section_title("Target balance & multicollinearity", "chart")
        bal = utils.load_table("ml_target_balance")
        fig = go.Figure(go.Bar(x=bal["label"].map({0: "Not in next order", 1: "In next order"}),
                               y=bal["rows"], marker_color=[OTHER_GREY, SERIES[0]],
                               text=[f"{v:.1f}%" for v in bal["share_pct"]], textposition="outside",
                               hovertemplate="%{x}: %{y:,} rows<extra></extra>"))
        fig.update_yaxes(range=[0, bal["rows"].max() * 1.2])
        utils.show_chart(fig, height=230, legend=False)
        st.dataframe(utils.load_table("ml_vif"), hide_index=True, use_container_width=True, height=220)
    with st.container(border=True):
        utils.section_title("Outlier check (IQR rule) — outliers kept, they are real behaviour", "shield")
        st.dataframe(utils.load_table("ml_feature_outliers"), hide_index=True, use_container_width=True)

# ---------------------------------------------------------------------------
with tabs[1]:
    comp = utils.load_table("ml_model_comparison")
    col1, col2 = st.columns(2)
    with col1, st.container(border=True):
        utils.section_title("Validation PR-AUC: default vs tuned", "chart")
        fig = go.Figure()
        for version, color in [("baseline", OTHER_GREY), ("tuned", SERIES[0])]:
            d = comp[comp["version"] == version]
            fig.add_trace(go.Bar(name=version.title(), x=d["model"], y=d["pr_auc"], marker_color=color,
                                 text=[f"{v:.3f}" for v in d["pr_auc"]], textposition="outside",
                                 hovertemplate="%{x} (" + version + "): %{y:.4f}<extra></extra>"))
        fig.update_layout(barmode="group", bargap=0.3)
        fig.update_yaxes(range=[0, min(1, comp["pr_auc"].max() * 1.2)], title="PR-AUC")
        utils.show_chart(fig, height=320)
    with col2, st.container(border=True):
        utils.section_title("Training time on the full training set", "clock")
        fig = go.Figure()
        for version, color in [("baseline", OTHER_GREY), ("tuned", SERIES[1])]:
            d = comp[comp["version"] == version]
            fig.add_trace(go.Bar(name=version.title(), x=d["model"], y=d["train_seconds"], marker_color=color,
                                 hovertemplate="%{x} (" + version + "): %{y:.1f}s<extra></extra>"))
        fig.update_layout(barmode="group", bargap=0.3)
        fig.update_yaxes(title="Seconds")
        utils.show_chart(fig, height=320)
    with st.container(border=True):
        utils.section_title("All results (validation set)", "shield")
        st.dataframe(comp, hide_index=True, use_container_width=True)
        html('<div class="muted">cv_pr_auc = mean of 3-fold customer-based cross-validation on the tuning subset · '
             'other metrics on the validation set at each model\'s best-F1 threshold · '
             'size_mb = saved pipeline size (complexity).</div>')
    col1, col2 = st.columns(2)
    with col1, st.container(border=True):
        utils.section_title("Do the engineered features help?", "star")
        st.dataframe(utils.load_table("ml_feature_ablation"), hide_index=True, use_container_width=True)
    with col2, st.container(border=True):
        utils.section_title("Selected model", "check")
        st.markdown(f"**{meta['model_name']}** ({meta['model_version']}) — highest validation PR-AUC.")
        # Show the settings of the model that was actually saved (read from the pipeline itself)
        loaded, _ = utils.load_model_bundle()
        model = loaded["pipeline"].stages[-1] if loaded else None
        model_params = {p.name: v for p, v in model.extractParamMap().items()} if model else {}
        shown = (meta.get("best_params", {}) if meta["model_version"] == "tuned" or model is None else
                 {k: model_params[k] for k in meta.get("best_params", {}) if k in model_params})
        st.caption("Settings of the saved model" + (" (Spark MLlib defaults)" if meta["model_version"] == "baseline" else ""))
        if shown:
            st.json(shown, expanded=True)
        if meta["model_version"] == "baseline" and meta.get("best_params"):
            with st.expander("Best tuned settings (scored slightly lower on validation, so not selected)"):
                st.json(meta["best_params"], expanded=True)

# ---------------------------------------------------------------------------
with tabs[2]:
    col1, col2, col3 = st.columns(3)
    with col1, st.container(border=True):
        utils.section_title("Confusion matrix (test)", "check")
        cm = utils.load_table("ml_confusion_matrix").set_index("Unnamed: 0").values
        fig = go.Figure(go.Heatmap(
            z=cm, x=["Predicted: no", "Predicted: yes"], y=["Actual: no", "Actual: yes"],
            text=[[f"{v:,}" for v in row] for row in cm], texttemplate="%{text}", textfont=dict(size=15),
            colorscale=[[0, SEQUENTIAL[0]], [1, SEQUENTIAL[4]]], showscale=False,
            hovertemplate="%{y}, %{x}: %{z:,}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        utils.show_chart(fig, height=300, legend=False)
    with col2, st.container(border=True):
        utils.section_title("ROC curve (test)", "chart")
        roc = utils.load_table("ml_roc_curve")
        fig = go.Figure([
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=OTHER_GREY, dash="dash"), name="Random"),
            go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", line=dict(color=SERIES[0], width=2.5),
                       name=f"Model (AUC {test['roc_auc']:.3f})")])
        fig.update_xaxes(title="False positive rate")
        fig.update_yaxes(title="True positive rate")
        utils.show_chart(fig, height=300)
    with col3, st.container(border=True):
        utils.section_title("Precision–recall (test)", "chart")
        pr = utils.load_table("ml_pr_curve")
        fig = go.Figure([
            go.Scatter(x=[0, 1], y=[meta["positive_rate"]] * 2, mode="lines",
                       line=dict(color=OTHER_GREY, dash="dash"), name="Random"),
            go.Scatter(x=pr["recall"], y=pr["precision"], mode="lines", line=dict(color=SERIES[1], width=2.5),
                       name=f"Model (PR-AUC {test['pr_auc']:.3f})")])
        fig.update_xaxes(title="Recall")
        fig.update_yaxes(title="Precision")
        utils.show_chart(fig, height=300)

    col1, col2 = st.columns(2)
    with col1, st.container(border=True):
        utils.section_title("Validation vs test", "shield")
        vt = utils.load_table("ml_val_vs_test")
        metrics = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
        fig = go.Figure()
        for (_, row), color in zip(vt.iterrows(), [OTHER_GREY, SERIES[0]]):
            fig.add_trace(go.Bar(name=row["set"].title(), x=metrics, y=[row[m] for m in metrics],
                                 marker_color=color, hovertemplate="%{x}: %{y:.4f}<extra></extra>"))
        fig.update_layout(barmode="group", bargap=0.3)
        fig.update_yaxes(range=[0, 1])
        utils.show_chart(fig, height=300)
        html('<div class="muted">Similar values mean the model generalises to new customers. '
             'The test set was used once, after the model was chosen.</div>')
    with col2, st.container(border=True):
        utils.section_title("Reliability: are scores probabilities?", "chart")
        cal = utils.load_table("ml_calibration")
        fig = go.Figure([
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=OTHER_GREY, dash="dash"),
                       name="Perfect calibration"),
            go.Scatter(x=cal["mean_score"], y=cal["observed_rate"], mode="lines+markers",
                       line=dict(color=SERIES[0], width=2.5), marker=dict(size=8), name="Model")])
        fig.update_xaxes(title="Average model score")
        fig.update_yaxes(title="Observed share reordered")
        utils.show_chart(fig, height=300)
        verdict = ("Scores are close to the observed rates." if meta["scores_are_calibrated"] else
                   "Scores are <b>not</b> calibrated probabilities, so the app calls them <b>scores</b> "
                   "and uses them only to rank products.")
        html(f'<div class="muted">Brier score {meta["brier_score"]:.4f}. {verdict}</div>')

# ---------------------------------------------------------------------------
with tabs[3]:
    col1, col2 = st.columns(2)
    with col1, st.container(border=True):
        utils.section_title("Errors by how often the customer bought the product", "repeat")
        e = utils.load_table("ml_error_by_times_bought")
        fig = go.Figure([
            go.Bar(name="Missed reorders (false negatives)", x=e["up_times_bought"], y=e["false_negatives"],
                   marker_color=SERIES[4]),
            go.Bar(name="Wrong predictions (false positives)", x=e["up_times_bought"], y=e["false_positives"],
                   marker_color=SERIES[1])])
        fig.update_layout(barmode="group")
        fig.update_xaxes(title="Times bought before (range)")
        utils.show_chart(fig, height=330)
        st.dataframe(e, hide_index=True, use_container_width=True)
    with col2, st.container(border=True):
        utils.section_title("Errors by department", "pie")
        e = utils.load_table("ml_error_by_department").sort_values("false_negatives", ascending=False)
        st.dataframe(e, hide_index=True, use_container_width=True, height=560)
    e_times = utils.load_table("ml_error_by_times_bought")
    fn_row = e_times.loc[e_times["false_negatives"].idxmax()]
    fp_row = e_times.loc[e_times["false_positives"].idxmax()]
    fn_share = fn_row["false_negatives"] / max(e_times["false_negatives"].sum(), 1)
    fp_share = fp_row["false_positives"] / max(e_times["false_positives"].sum(), 1)
    html(f'<div class="muted">{fn_share:.0%} of missed reorders are products bought {fn_row["up_times_bought"]} '
         f'times before; {fp_share:.0%} of wrong "yes" predictions are products bought {fp_row["up_times_bought"]} '
         f'times before. (Ranges in pandas notation: (1, 2] means 2.)</div>')

# ---------------------------------------------------------------------------
with tabs[4]:
    col1, col2 = st.columns([1, 1.1])
    with col1, st.container(border=True):
        utils.section_title("Global importance (mean |SHAP|)", "star")
        imp = utils.load_table("ml_shap_importance").head(15).iloc[::-1]
        fig = go.Figure(go.Bar(x=imp["mean_abs_shap"], y=imp["description"], orientation="h",
                               marker_color=SERIES[0], customdata=imp["feature"],
                               hovertemplate="%{y} (%{customdata}): %{x:.4f}<extra></extra>"))
        fig.update_xaxes(title="Average impact on the model score")
        utils.show_chart(fig, height=520, legend=False)
    with col2, st.container(border=True):
        utils.section_title("SHAP summary plot", "chart")
        summary = FIGURES_DIR / "13_1_shap_summary.png"
        if summary.exists():
            st.image(str(summary), use_container_width=True)
        html('<div class="muted">Each dot is one prediction. Dots to the right pushed the score up. '
             'Colour shows the feature value (red = high, blue = low).</div>')
    with st.container(border=True):
        utils.section_title("How to read this", "bulb")
        top = utils.load_table("ml_shap_importance").head(3)["description"].tolist()
        st.markdown(f"The model relies most on **{top[0]}**, **{top[1]}** and **{top[2]}**. "
                    "The summary plot shows the direction: dots on the right raised the score. "
                    "See the **Predictions & Recommendations** page for an explanation of single predictions.")
        local = FIGURES_DIR / "13_2_shap_local_examples.png"
        if local.exists():
            st.image(str(local), caption="Local explanations: one likely and one unlikely product (test set)",
                     use_container_width=True)
