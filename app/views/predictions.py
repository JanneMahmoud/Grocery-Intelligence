"""Predictions & Recommendations - score a customer's next order and explain it."""

import plotly.graph_objects as go
import streamlit as st

import utils
from utils import BRAND, OTHER_GREY, SERIES, html

utils.page_header("Predictions & Recommendations",
                  "Which previously bought products will this customer put in their next basket?")
html('<div class="gold-rule"></div>')

bundle = utils.model_bundle_or_stop()
meta = bundle["meta"]
customers = bundle["customers"]
customer_ids = sorted(customers["user_id"].unique())

# ---------------------------------------------------------------------------
# 1. Choose a customer (with input validation)
# ---------------------------------------------------------------------------
with st.container(border=True):
    utils.section_title("1 · Choose a customer", "users",
                        f"{len(customer_ids):,} test customers — never used for training")
    c1, c2 = st.columns([1, 1])
    picked = c1.selectbox("Select a customer", customer_ids, format_func=lambda u: f"Customer #{u}")
    typed = c2.text_input("…or type a customer ID", placeholder="e.g. " + str(customer_ids[-1]))

    user_id = picked
    if typed.strip():
        if not typed.strip().isdigit():
            st.error("Customer ID must be a whole number (digits only).")
            st.stop()
        if int(typed) not in set(customer_ids):
            st.error(f"Customer #{typed} is not in the test set. Choose an ID from the list "
                     f"(IDs from {customer_ids[0]} to {customer_ids[-1]}, not all numbers exist).")
            st.stop()
        user_id = int(typed)

history = customers[customers["user_id"] == user_id]
if history.empty:
    st.warning("This customer has no purchase history, so no predictions can be made.")
    st.stop()

first = history.iloc[0]
cols = st.columns(5)
cards = [("Past orders", f"{int(first['u_total_orders'])}", "cart", "prior orders"),
         ("Avg. days between orders", f"{first['u_avg_days_between']:.1f}", "clock", "days"),
         ("Avg. basket size", f"{first['u_avg_basket_size']:.1f}", "basket", "items"),
         ("Products bought before", f"{len(history)}", "star", "candidates to score"),
         ("Shopping frequency", str(first.get("cadence_group", "–")).split(" (")[0], "users", "rule-based group")]
for col, card in zip(cols, cards):
    col.markdown(utils.kpi_card(*card), unsafe_allow_html=True)
st.write("")
if len(history) < 5:
    st.info("This customer has a short product history, so there are few products to rank.")

# ---------------------------------------------------------------------------
# 2. Purchase history
# ---------------------------------------------------------------------------
with st.expander("Previously purchased products", expanded=False):
    st.dataframe(
        history.sort_values("up_times_bought", ascending=False)[
            ["product_name", "department", "aisle", "up_times_bought", "up_orders_since_last"]]
        .assign(product_name=lambda h: [utils.with_emoji(n, dep) for n, dep in zip(h["product_name"], h["department"])])
        .rename(
            columns={"up_times_bought": "times bought", "up_orders_since_last": "orders since last bought"}),
        hide_index=True, use_container_width=True, height=320)

# ---------------------------------------------------------------------------
# 3. Generate predictions
# ---------------------------------------------------------------------------
with st.container(border=True):
    utils.section_title("2 · Predict the next order", "brain", f"model: {meta['model_name']}")
    c1, c2 = st.columns([2, 1])
    top_n = c1.slider("How many products to recommend", 4, min(24, max(4, len(history))), min(8, len(history)))
    generate = c2.button("Generate predictions", type="primary", use_container_width=True)
    if generate:
        st.session_state["predicted_user"] = user_id

if st.session_state.get("predicted_user") != user_id:
    html('<div class="muted">Press <b>Generate predictions</b> to score this customer\'s products.</div>')
    st.stop()

ranked = utils.predict_customer(user_id)
top = ranked.head(top_n)
actual_reorders = int(ranked["label"].sum())
hits = int(top["label"].sum())

html('<div class="product-grid">' + "".join(
    utils.product_card(r.product_name, r.department, f"Reorder score {r.score:.2f}",
                       "✓ in actual next order" if r.label == 1 else "not in next order",
                       highlight=r.label == 1)
    for r in top.itertuples()) + "</div>")
st.write("")
html(f'<div class="muted">Scores rank products from most to least likely. They are model <b>scores</b>, '
     f'{"close to" if meta["scores_are_calibrated"] else "not"} calibrated probabilities. '
     f'Green border = the product really was in this customer\'s next order.</div>')

# ---------------------------------------------------------------------------
# 4. Actual vs predicted for this customer
# ---------------------------------------------------------------------------
col1, col2 = st.columns([1.3, 1])
with col1, st.container(border=True):
    utils.section_title("Scores vs. what the customer actually bought", "chart")
    d = top.iloc[::-1]
    fig = go.Figure(go.Bar(
        x=d["score"], y=[utils.with_emoji(n, dep, 36) for n, dep in zip(d["product_name"], d["department"])],
        orientation="h",
        marker_color=[SERIES[2] if l == 1 else OTHER_GREY for l in d["label"]],
        customdata=d[["product_name", "up_times_bought"]].values,
        hovertemplate="%{customdata[0]}<br>score %{x:.3f} · bought %{customdata[1]}× before<extra></extra>"))
    fig.add_vline(x=meta["threshold"], line_dash="dash", line_color=SERIES[0],
                  annotation_text="decision threshold", annotation_font_color=BRAND["cream"])
    fig.update_xaxes(title="Reorder score", range=[0, 1])
    utils.show_chart(fig, height=max(300, 34 * top_n + 60), legend=False)
    html(f'<div class="muted"><span style="color:{SERIES[2]}">■</span> in actual next order &nbsp; '
         f'<span style="color:{OTHER_GREY}">■</span> not in next order</div>')
with col2, st.container(border=True):
    utils.section_title("How well did we do for this customer?", "check")
    k1, k2 = st.columns(2)
    k1.markdown(utils.kpi_card(f"Hits in top {top_n}", f"{hits}", "check",
                               f"precision {hits / top_n:.0%}"), unsafe_allow_html=True)
    recall_text = f"recall {hits / actual_reorders:.0%}" if actual_reorders else "no reorders in next order"
    k2.markdown(utils.kpi_card("Reorders in next order", f"{actual_reorders}", "repeat", recall_text),
                unsafe_allow_html=True)
    above = int(ranked["predicted"].sum())
    html(f'<div class="muted" style="margin-top:10px">{above} of {len(ranked)} products are above the model\'s '
         f'decision threshold ({meta["threshold"]:.2f}). The next order can also contain products the customer '
         f'never bought before — those cannot be predicted by this model.</div>')

# ---------------------------------------------------------------------------
# 5. Explain one prediction (SHAP)
# ---------------------------------------------------------------------------
with st.container(border=True):
    utils.section_title("3 · Why this score? (Explainable AI)", "bulb")
    emoji_of = dict(zip(top["product_name"], [utils.product_emoji(n, dep) for n, dep in zip(top["product_name"], top["department"])]))
    choice = st.selectbox("Explain the prediction for", top["product_name"].tolist(),
                          format_func=lambda n: f"{emoji_of.get(n, '')} {n}")
    row = top[top["product_name"] == choice].iloc[0]
    explanation = utils.explain_prediction(ranked, row["product_id"])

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
        html(f'<div class="section-title" style="font-size:1.2rem"><span class="emoji-inline">'
             f'{emoji_of.get(row["product_name"], "")}</span>{row["product_name"]}</div>'
             f'<div class="muted">Reorder score <b style="color:{BRAND["cream"]}">{row["score"]:.2f}</b> · '
             f'rank {int(row["rank"])} of {len(ranked)} · '
             f'{"in" if row["label"] == 1 else "not in"} the actual next order</div><br>')
        for sentence in utils.xai.plain_language(explanation, top=4):
            html(f'<div style="padding:6px 0;border-bottom:1px solid rgba(168,138,82,.2)">• {sentence}</div>')
        html('<br><div class="muted">Bars show SHAP contributions: how much each feature moved this score '
             'compared with the model\'s average. Green raises, terracotta lowers.</div>')

# ---------------------------------------------------------------------------
# 6. Complementary products from the Market Basket Analysis
# ---------------------------------------------------------------------------
with st.container(border=True):
    utils.section_title("4 · Often bought together with these products", "basket", "from FP-Growth rules")
    if not utils.table_exists("mba_rules"):
        st.info("Run the Market Basket section of notebook 01 to enable this.")
    else:
        rules = utils.load_table("mba_rules")
        single = rules[~rules["antecedent_ids"].astype(str).str.contains(r"\|")
                       & ~rules["consequent_ids"].astype(str).str.contains(r"\|")]
        owned = set(ranked["product_name"])
        suggestions = (single[single["antecedent_names"].isin(top["product_name"])
                              & ~single["consequent_names"].isin(owned)]
                       .sort_values("lift", ascending=False)
                       .drop_duplicates("consequent_names").head(6))
        if suggestions.empty:
            st.info("None of the recommended products appear in a strong association rule.")
        else:
            depts = utils.load_table("product_stats").set_index("product_name")["department"].to_dict()
            html('<div class="product-grid">' + "".join(
                utils.product_card(r.consequent_names, depts.get(r.consequent_names, ""),
                                   f"lift {r.lift:.2f}", f"with {utils.short(r.antecedent_names, 24)}")
                for r in suggestions.itertuples()) + "</div>")
            html('<div class="muted" style="margin-top:8px">New products this customer has never bought, '
                 'suggested because they often appear in the same basket as a recommended product '
                 '(lift > 1 = more often than by chance).</div>')
