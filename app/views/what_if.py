"""What-if Predictor - type your own values, every input is validated before the model sees it."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import utils
from utils import BRAND, OTHER_GREY, SERIES, html

utils.page_header("What-if Predictor",
                  "Type your own customer and product values and see the reorder score. "
                  "Every input is checked first.")
html('<div class="gold-rule"></div>')

bundle = utils.model_bundle_or_stop()
meta, customers = bundle["meta"], bundle["customers"]
KNOWN_DEPARTMENTS = sorted(customers["department"].dropna().unique())
OTHER_DEPT = "Other (type a new one)…"

# ---------------------------------------------------------------------------
# Input definitions: (key, label, kind, required, hard min, hard max)
#   kind "int" = whole number, "float" = any number
#   required inputs must be filled; optional ones may be left empty and are
#   then filled by the pipeline's imputer (median), exactly as during training.
#   Three model features are CALCULATED from the inputs (see derive()) so they
#   can never contradict each other.
# ---------------------------------------------------------------------------
GROUPS = {
    "Customer": [
        ("u_total_orders", "Customer's number of past orders", "int", True, 1, 100),
        ("u_avg_days_between", "Average days between orders", "float", False, 0, 30),
        ("u_avg_basket_size", "Average basket size (items)", "float", False, 1, 145),
        ("u_reorder_ratio", "Overall reorder habit (0–1)", "float", False, 0, 1),
        ("u_distinct_products", "Different products bought", "int", False, 1, 50_000),
    ],
    "Product": [
        ("p_purchases", "Product popularity (times bought by everyone)", "int", False, 1, 10_000_000),
        ("p_buyers", "Customers who buy the product", "int", False, 1, 1_000_000),
        ("p_reorder_rate", "Product's reorder rate (0–1)", "float", False, 0, 1),
        ("p_avg_cart_position", "Product's usual cart position", "float", False, 1, 145),
        ("aisle_reorder_rate", "Aisle's reorder rate (0–1)", "float", False, 0, 1),
    ],
    "This customer × this product": [
        ("up_times_bought", "Times this customer bought it", "int", True, 1, 100),
        ("up_first_order", "First bought in order number…", "int", True, 1, 100),
        ("up_last_order", "Last bought in order number…", "int", True, 1, 100),
        ("up_avg_cart_position", "Customer's usual cart position for it", "float", False, 1, 145),
    ],
    "Next order": [
        ("t_order_dow", "Day of the next order (0–6)", "int", False, 0, 6),
        ("t_order_hour", "Hour of the next order (0–23)", "int", False, 0, 23),
        ("t_days_since_prior", "Days since the previous order (0–30)", "float", False, 0, 30),
    ],
}
FIELDS = {f[0]: f for group in GROUPS.values() for f in group}


def typical_values():
    """Median of the test customers' rows (a realistic starting point)."""
    med = customers[meta["numeric_features"]].median()
    total = int(round(med["u_total_orders"]))
    times = max(1, int(round(med["up_times_bought"])))
    last = total - int(round(med["up_orders_since_last"]))
    first = max(1, last - times + 1)
    values = {k: med[k] for k in FIELDS if k in med.index}
    values.update(u_total_orders=total, up_times_bought=times, up_first_order=first, up_last_order=last)
    return {k: (f"{int(round(v))}" if FIELDS[k][2] == "int" else f"{v:.3g}") for k, v in values.items()}


def set_form(values, department):
    """New starting values. The widget keys get a new version number, so Streamlit creates fresh
    input boxes with these values (changing values inside a form directly is not reliable)."""
    st.session_state.pop("wi_result", None)
    st.session_state["wi_defaults"] = {"values": values, "department": department}
    st.session_state["wi_version"] = st.session_state.get("wi_version", 0) + 1


if "wi_defaults" not in st.session_state:
    set_form(typical_values(), customers["department"].mode()[0])
defaults, version = st.session_state["wi_defaults"], st.session_state["wi_version"]


def parse_and_validate(raw, dept_choice, dept_typed):
    """Return (row of model inputs, errors, notes, warnings). Nothing is sent to the model if errors."""
    values, errors, notes, warnings = {}, [], [], []

    for key, label, kind, required, lo, hi in FIELDS.values():
        text = raw[key].strip()
        if text == "":                                               # missing entry
            if required:
                errors.append(f"**{label}** is required.")
            else:
                values[key] = np.nan
                notes.append(label)
            continue
        try:                                                         # type
            number = float(text.replace(",", ""))
        except ValueError:
            errors.append(f"**{label}** must be a number (you typed “{text}”).")
            continue
        if not np.isfinite(number):
            errors.append(f"**{label}** must be a finite number.")
            continue
        if kind == "int" and not number.is_integer():
            errors.append(f"**{label}** must be a whole number (you typed {text}).")
            continue
        if not lo <= number <= hi:                                   # range
            errors.append(f"**{label}** must be between {lo:,} and {hi:,} (you typed {text}).")
            continue
        values[key] = number

    # invalid combinations (only when the values involved are valid)
    def ok(*keys):
        return all(k in values and not pd.isna(values[k]) for k in keys)
    if ok("up_last_order", "u_total_orders") and values["up_last_order"] > values["u_total_orders"]:
        errors.append("**Last bought in order** cannot be after the customer's number of past orders.")
    if ok("up_first_order", "up_last_order") and values["up_first_order"] > values["up_last_order"]:
        errors.append("**First bought in order** cannot be after **last bought in order**.")
    if ok("up_times_bought", "up_first_order", "up_last_order") and \
            values["up_times_bought"] > values["up_last_order"] - values["up_first_order"] + 1:
        errors.append("**Times bought** cannot be more than the number of orders between the first and "
                      "the last purchase.")
    if ok("up_times_bought", "u_total_orders") and values["up_times_bought"] > values["u_total_orders"]:
        errors.append("**Times bought** cannot be more than the customer's number of past orders.")
    if ok("p_buyers", "p_purchases") and values["p_buyers"] > values["p_purchases"]:
        errors.append("**Customers who buy the product** cannot be more than its total purchases.")

    # category: required, unknown values are allowed but flagged
    department = dept_typed.strip().lower() if dept_choice == OTHER_DEPT else dept_choice
    if not department:
        errors.append("**Department** is required (pick one or type a name).")
    elif department not in KNOWN_DEPARTMENTS:
        warnings.append(f"Department “{department}” was not seen in training. The model ignores it "
                        f"(its department effect is zero), so the score relies on the other inputs.")
    values["department"] = department
    return values, errors, notes, warnings


def derive(values):
    """Calculate the three ratio features exactly as Spark does in src/feature_engineering.py."""
    total, times = values["u_total_orders"], values["up_times_bought"]
    first, last = values["up_first_order"], values["up_last_order"]
    row = {k: v for k, v in values.items() if k not in ("up_first_order", "up_last_order")}
    row["up_order_rate"] = times / total
    row["up_orders_since_last"] = total - last
    row["up_rate_since_first"] = times / (total - first + 1)
    return pd.DataFrame([row])[bundle["features"]]


# ---------------------------------------------------------------------------
# 1. Inputs
# ---------------------------------------------------------------------------
with st.container(border=True):
    utils.section_title("1 · Enter the values", "star",
                        "required fields are marked *; optional fields may be left empty")
    b1, b2, _ = st.columns([1, 1, 3])
    if b1.button("Fill typical values", use_container_width=True):
        set_form(typical_values(), customers["department"].mode()[0])
        st.rerun()
    if b2.button("Clear all", use_container_width=True):
        set_form({}, KNOWN_DEPARTMENTS[0])
        st.rerun()

    raw = {}
    with st.form(f"what_if_{version}"):
        group_cols = st.columns(len(GROUPS))
        for col, (group, fields) in zip(group_cols, GROUPS.items()):
            col.markdown(f"**{group}**")
            for key, label, kind, required, lo, hi in fields:
                raw[key] = col.text_input(label + (" *" if required else ""), value=defaults["values"].get(key, ""),
                                          key=f"wi_{key}_{version}",
                                          help=f"{'Whole number' if kind == 'int' else 'Number'} from {lo:,} to {hi:,}"
                                               + ("" if required else " · may be left empty"))
            if group == "Product":
                options = KNOWN_DEPARTMENTS + [OTHER_DEPT]
                dept_choice = col.selectbox("Department *", options, key=f"wi_department_{version}",
                                            index=options.index(defaults["department"]),
                                            format_func=lambda d: d if d == OTHER_DEPT else f"{utils.department_emoji(d)} {d}")
                dept_typed = col.text_input("New department name", key=f"wi_dept_typed_{version}",
                                            help="Only used when “Other” is selected")
        submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

if not submitted and "wi_result" not in st.session_state:
    st.info("Change any value and press **Predict**. Try an empty required field, letters, or a value out of "
            "range to see the input checks.")
    st.stop()

if submitted:
    st.session_state["wi_result"] = parse_and_validate(raw, dept_choice, dept_typed)
values, errors, notes, warnings = st.session_state["wi_result"]

# ---------------------------------------------------------------------------
# 2. Checks
# ---------------------------------------------------------------------------
if errors:
    st.error("Please fix these inputs - nothing was sent to the model:\n\n" +
             "\n".join(f"- {e}" for e in errors))
    st.stop()
for w in warnings:
    st.warning(w)
if notes:
    st.info("Left empty, filled automatically with the training median: " + ", ".join(notes) + ".")

X = derive(values)
lo_seen, hi_seen = customers[meta["numeric_features"]].min(), customers[meta["numeric_features"]].max()
outside = [utils.xai.friendly(c) for c in meta["numeric_features"]
           if not pd.isna(X.iloc[0][c]) and not lo_seen[c] <= X.iloc[0][c] <= hi_seen[c]]
if outside:
    st.warning("Valid, but outside the range seen in the data, so the score is less reliable: "
               + ", ".join(outside) + ".")

# ---------------------------------------------------------------------------
# 3. Prediction + explanation (same saved pipeline as every other page)
# ---------------------------------------------------------------------------
score = float(utils.mt.positive_scores(bundle["pipeline"], X)[0])
likely = score >= meta["threshold"]
shap_df = utils.xai.shap_table(bundle["explainer"], bundle["pipeline"], X)
explanation = utils.xai.explain_row(shap_df.iloc[0], X.iloc[0])
explanation["value"] = [("empty (filled automatically)" if not isinstance(v, str) and pd.isna(v) else v)
                        for v in explanation["value"]]

with st.container(border=True):
    utils.section_title("2 · Result", "check")
    c1, c2, c3 = st.columns(3)
    c1.markdown(utils.kpi_card("Reorder score", f"{score:.2f}" if score >= 0.01 else "< 0.01", "star",
                               "≈ probability (calibrated)" if meta.get("scores_are_calibrated") else "ranking score"),
                unsafe_allow_html=True)
    c2.markdown(utils.kpi_card("Prediction", "Likely" if likely else "Unlikely", "repeat",
                               f"decision threshold {meta['threshold']:.2f}"), unsafe_allow_html=True)
    c3.markdown(utils.kpi_card("Calculated inputs", f"{X.iloc[0]['up_order_rate']:.2f}", "basket",
                               f"share of orders · {int(X.iloc[0]['up_orders_since_last'])} orders since last"),
                unsafe_allow_html=True)

    col1, col2 = st.columns([1.4, 1])
    with col1:
        e = explanation.head(10).iloc[::-1]
        fig = go.Figure(go.Bar(
            x=e["contribution"], y=e["description"], orientation="h",
            marker_color=[SERIES[2] if c > 0 else SERIES[4] for c in e["contribution"]],
            customdata=e["value"].map(utils.xai.format_value),
            hovertemplate="%{y}<br>value: %{customdata}<br>contribution: %{x:+.3f}<extra></extra>"))
        fig.add_vline(x=0, line_color=OTHER_GREY)
        fig.update_xaxes(title="← lowers score · raises score →")
        utils.show_chart(fig, height=380, legend=False)
    with col2:
        html(f'<div class="muted">Why <b style="color:{BRAND["cream"]}">{score:.3f}</b>? The strongest reasons:</div><br>')
        for sentence in utils.xai.plain_language(explanation, top=4):
            html(f'<div style="padding:6px 0;border-bottom:1px solid rgba(168,138,82,.2)">• {sentence}</div>')
        html('<br><div class="muted">Same saved pipeline and SHAP explainer as the Predictions page. '
             'The three ratio features are calculated from your inputs exactly as Spark calculates them.</div>')
