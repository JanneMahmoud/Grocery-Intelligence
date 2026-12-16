"""Overview - the main dashboard (layout inspired by the design reference)."""

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import utils
from utils import BRAND, OTHER_GREY, SEQUENTIAL, SERIES, fmt_num, fmt_pct, html

# ---------------------------------------------------------------------------
# Data (all prepared by the notebooks)
# ---------------------------------------------------------------------------
kpis = utils.load_kpis()
day_hour = utils.load_table("orders_by_day_hour")
dept_day_hour = utils.load_table("items_by_department_day_hour")
aisle_stats = utils.load_table("aisle_stats")
cadence = utils.load_table("shopper_cadence_groups")
itemsets = utils.load_table("mba_itemsets")
product_stats = utils.load_table("product_stats")

# ---------------------------------------------------------------------------
# Header + filters
# ---------------------------------------------------------------------------
html(f'<div class="hero">{utils.image_tag("hero_produce.jpg", "hero-img", "Fresh groceries", "")}'
     '<div class="hero-text"><h1>Grocery Analytics Dashboard</h1>'
     '<p>Data-driven insights from 3.4 million Instacart orders — Big Data meets Machine Learning</p>'
     '</div></div>')

departments = sorted(dept_day_hour["department"].unique())
f1, f2, f3 = st.columns([1, 1, 1.4])
dept = f1.selectbox("Department", ["All departments"] + departments)
day = f2.selectbox("Shopping day", ["All days"] + list(utils.DAY_LABELS.values()),
                   help="Instacart did not document which number is Sunday.")
hours = f3.select_slider("Shopping hours", options=list(range(24)), value=(0, 23),
                         format_func=lambda h: f"{h:02d}:00")
html('<div class="gold-rule"></div>')


def time_filter(df):
    mask = df["order_hour_of_day"].between(hours[0], hours[1])
    if day != "All days":
        mask &= df["order_dow"] == int(day.split()[-1])
    return df[mask]


dh = time_filter(day_hour)
ddh = time_filter(dept_day_hour)
ddh_dept = ddh if dept == "All departments" else ddh[ddh["department"] == dept]
scope = f"{day} · {hours[0]:02d}:00–{hours[1]:02d}:59"

if dh.empty or ddh_dept["items"].sum() == 0:
    st.warning("No orders match this selection. Widen the day or hour filter.")
    st.stop()

# ---------------------------------------------------------------------------
# KPI row
# ---------------------------------------------------------------------------
n_orders = dh["orders"].sum()
avg_basket = dh["items"].sum() / n_orders
reorder_rate = ddh_dept["reorders"].sum() / ddh_dept["items"].sum()

if dept == "All departments":
    insight = kpis["findings"][0]
else:
    share = ddh_dept["items"].sum() / ddh["items"].sum()
    overall = ddh["reorders"].sum() / ddh["items"].sum()
    insight = (f"{dept.title()} makes up {share:.1%} of items bought in this time window, "
               f"with a reorder rate of {reorder_rate:.1%} (all departments: {overall:.1%}).")

k1, k2, k3, k4, k5 = st.columns([1, 1, 1, 1, 1.35])
k1.markdown(utils.kpi_card("Prior Orders", fmt_num(n_orders), "cart", scope), unsafe_allow_html=True)
k2.markdown(utils.kpi_card("Unique Customers", fmt_num(kpis["kpis"]["unique_customers"]), "users",
                           "all customers in the dataset"), unsafe_allow_html=True)
k3.markdown(utils.kpi_card("Avg. Basket Size", f"{avg_basket:.1f}", "basket", "items per order · " + scope),
            unsafe_allow_html=True)
k4.markdown(utils.kpi_card("Reorder Rate", fmt_pct(reorder_rate), "repeat",
                           dept.lower() if dept != "All departments" else "share of items reordered"),
            unsafe_allow_html=True)
k5.markdown(utils.insight_card("Key Insight", insight), unsafe_allow_html=True)
st.write("")

# ---------------------------------------------------------------------------
# Row 2: activity · departments · ML
# ---------------------------------------------------------------------------
c1, c2, c3 = st.columns([1.3, 1, 1])

with c1, st.container(border=True):
    utils.section_title("Orders & Customer Activity", "chart", scope)
    view = st.radio("View", ["By hour", "By day"], horizontal=True, label_visibility="collapsed")
    if view == "By hour":
        source = day_hour if day == "All days" else day_hour[day_hour["order_dow"] == int(day.split()[-1])]
        series = source.groupby("order_hour_of_day")["orders"].sum()
        fig = go.Figure(go.Scatter(
            x=series.index, y=series.values, mode="lines+markers", line=dict(color=SERIES[0], width=2.5),
            marker=dict(size=7), fill="tozeroy", fillcolor="rgba(184,137,45,0.12)",
            hovertemplate="%{x}:00 — %{y:,} orders<extra></extra>"))
        fig.add_vrect(x0=hours[0] - 0.5, x1=hours[1] + 0.5, fillcolor=BRAND["olive"], opacity=0.10, line_width=0)
        fig.update_xaxes(title="Hour of day", dtick=3)
    else:
        source = day_hour[day_hour["order_hour_of_day"].between(hours[0], hours[1])]
        series = source.groupby("order_dow")["orders"].sum()
        colors = [SERIES[0] if day in ("All days", f"Day {d}") else OTHER_GREY for d in series.index]
        fig = go.Figure(go.Bar(x=[f"Day {d}" for d in series.index], y=series.values, marker_color=colors,
                               hovertemplate="%{x} — %{y:,} orders<extra></extra>"))
    fig.update_yaxes(title="Orders")
    utils.show_chart(fig, height=290, legend=False)

with c2, st.container(border=True):
    if dept == "All departments":
        utils.section_title("Product Demand by Department", "pie", scope)
        totals = ddh.groupby("department")["items"].sum().sort_values(ascending=False)
        top = totals.head(5)
        labels = [f"{utils.department_emoji(d)} {d.title()}" for d in top.index] + ["Other"]
        values = list(top.values) + [totals.iloc[5:].sum()]
        centre = "items"
    else:
        utils.section_title(f"Top Aisles in {dept.title()}", "pie", "all times")
        aisles = aisle_stats[aisle_stats["department"] == dept].sort_values("purchases", ascending=False)
        labels = [a.title() for a in aisles["aisle"].head(5)] + (["Other"] if len(aisles) > 5 else [])
        values = list(aisles["purchases"].head(5)) + ([aisles["purchases"].iloc[5:].sum()] if len(aisles) > 5 else [])
        centre = "items"
    colors = SERIES[: len(labels) - 1] + [OTHER_GREY] if labels[-1] == "Other" else SERIES[: len(labels)]
    fig = go.Figure(go.Pie(labels=labels, values=values, hole=0.62, sort=False,
                           marker=dict(colors=colors, line=dict(color=BRAND["surface"], width=2)),
                           textinfo="none", hovertemplate="%{label}: %{value:,} items (%{percent})<extra></extra>"))
    fig.add_annotation(text=f"<b>{fmt_num(sum(values))}</b><br><span style='font-size:11px'>{centre}</span>",
                       showarrow=False, font=dict(size=20, color=BRAND["cream"]))
    fig.update_layout(legend=dict(orientation="v", x=1.0, y=0.5, yanchor="middle"))
    st.plotly_chart(utils.style_fig(fig, 290, legend=True, margin=dict(l=0, r=0, t=10, b=10)),
                    use_container_width=True, config={"displayModeBar": False})

with c3, st.container(border=True):
    utils.section_title("Machine Learning Insights", "brain")
    meta_path = utils.MODELS_DIR / "model_metadata.json"
    if not meta_path.exists() or not utils.table_exists("ml_shap_importance"):
        st.info("Run notebooks/02_machine_learning.py to show model results here.")
    else:
        meta = utils.load_json(str(meta_path))
        t = meta["test_metrics"]
        html(f'<div style="text-align:center;margin:4px 0 10px"><span class="badge">{utils.icon("check", 18)}'
             f'Test F1 {t["f1"]:.2f} · ROC-AUC {t["roc_auc"]:.2f}</span></div>'
             f'<div class="muted" style="text-align:center">{meta["model_name"]} · predicts if a previously '
             f'bought product is in the next order</div>')
        top3 = utils.load_table("ml_shap_importance").head(3)
        html('<div style="margin-top:10px;font-weight:600">Top predictive features</div>'
             '<ol class="feature-list">' + "".join(f"<li>{d}</li>" for d in top3["description"]) + "</ol>")
        cm = utils.load_table("ml_confusion_matrix").set_index("Unnamed: 0").values
        cm_norm = cm / cm.sum(axis=1, keepdims=True)
        fig = go.Figure(go.Heatmap(
            z=cm_norm, x=["Predicted no", "Predicted yes"], y=["Actual no", "Actual yes"],
            text=[[f"{v:.2f}" for v in row] for row in cm_norm], texttemplate="%{text}",
            textfont=dict(size=14, color="#1C1B18"),
            colorscale=[[0, SEQUENTIAL[2]], [1, SEQUENTIAL[5]]], showscale=False, xgap=3, ygap=3,
            hovertemplate="%{y}, %{x}: %{z:.1%} of the row<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        utils.show_chart(fig, height=170, legend=False)
        html('<div class="muted">Confusion matrix (test set, share of each actual class)</div>')

# ---------------------------------------------------------------------------
# Row 3: market basket · shopper groups · recommendations
# ---------------------------------------------------------------------------
c1, c2, c3 = st.columns([1.3, 1, 1.2])

with c1, st.container(border=True):
    utils.section_title("Market Basket Analysis", "basket", "frequent pairs · all orders")
    pairs = itemsets[itemsets["size"] == 2].copy()
    if dept != "All departments":
        dept_ids = set(product_stats.loc[product_stats["department"] == dept, "product_id"].astype(str))
        pairs = pairs[pairs["items"].astype(str).str.split("|").apply(lambda ids: bool(set(ids) & dept_ids))]
    pairs = pairs.head(5)
    if pairs.empty:
        st.info("No frequent pairs include this department at the chosen support threshold.")
    else:
        max_support = pairs["support"].max()
        rows_html = "".join(
            f'<div class="pair-row"><span class="pair-rank">{i}</span>'
            f'<span class="pair-name" title="{r.products}">'
            f'{" ".join(utils.product_emoji(p.strip()) for p in str(r.products).split(" + "))} {r.products}</span>'
            f'<div class="pair-bar"><div style="width:{100 * r.support / max_support:.0f}%"></div></div>'
            f'<span class="pair-val">{r.support:.2%}</span></div>'
            for i, r in enumerate(pairs.itertuples(), 1))
        st.markdown(rows_html + '<div class="muted" style="margin-top:6px">Support = share of all orders '
                      'containing both products</div>', unsafe_allow_html=True)

        # Mini network: the most connected product in the centre, the others around it
        id_to_name = dict(zip(product_stats["product_id"].astype(str), product_stats["product_name"]))
        edges = [tuple(s.split("|")) for s in pairs["items"].astype(str)]
        degree = pd.Series([n for e in edges for n in e]).value_counts()
        centre_node, others = degree.index[0], list(degree.index[1:])
        pos = {centre_node: (0, 0)}
        for k, node in enumerate(others):
            angle = 2 * math.pi * k / max(len(others), 1) + math.pi / 2
            pos[node] = (math.cos(angle), math.sin(angle))
        fig = go.Figure()
        for (a, b), sup in zip(edges, pairs["support"]):
            fig.add_trace(go.Scatter(x=[pos[a][0], pos[b][0]], y=[pos[a][1], pos[b][1]], mode="lines",
                                     line=dict(color=BRAND["brass"], width=1 + 6 * sup / max_support),
                                     hoverinfo="skip"))
        nodes = list(pos)
        fig.add_trace(go.Scatter(
            x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text",
            marker=dict(size=[44 if n == centre_node else 30 for n in nodes],
                        color=[SERIES[0] if n == centre_node else "#4A5A3C" for n in nodes],
                        line=dict(color=BRAND["surface"], width=2)),
            text=[utils.with_emoji(id_to_name.get(n, n), max_chars=26) for n in nodes],
            textposition=["top center" if n == centre_node else "bottom center" for n in nodes],
            textfont=dict(size=10, color=BRAND["cream"]),
            hovertext=[id_to_name.get(n, n) for n in nodes], hoverinfo="text"))
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False, range=[-1.45, 1.35])
        fig.update_xaxes(range=[-1.9, 1.9])
        utils.show_chart(fig, height=260, legend=False)

with c2, st.container(border=True):
    utils.section_title("Customer Shopping Behaviour", "users", "rule-based groups")
    labels = cadence["cadence_group"].str.replace(" (", "<br>(", regex=False).str.replace(
        "Every ", "Every<br>", regex=False)
    fig = go.Figure(go.Bar(
        x=labels, y=cadence["share_pct"], marker_color=SERIES[0],
        text=[f"{v:.1f}%" for v in cadence["share_pct"]], textposition="outside",
        textfont=dict(color=BRAND["cream"]),
        customdata=cadence[["customers", "avg_orders", "avg_basket_size", "avg_reorder_ratio"]].values,
        hovertemplate="%{customdata[0]:,} customers<br>avg orders %{customdata[1]}"
                      "<br>avg basket %{customdata[2]}<br>avg reorder share %{customdata[3]:.0%}<extra></extra>"))
    fig.update_yaxes(title="% of customers", range=[0, cadence["share_pct"].max() * 1.25])
    fig.update_xaxes(tickangle=0, tickfont=dict(size=10))
    utils.show_chart(fig, height=245, legend=False)
    html('<div class="muted">Groups by average days between orders (computed from all orders).</div>')

with c3, st.container(border=True):
    utils.section_title("Product Recommendations", "star")
    bundle, error = utils.load_model_bundle()
    if error:
        st.info("Run notebooks/02_machine_learning.py to show recommendations.")
    else:
        example_user = int(sorted(bundle["customers"]["user_id"].unique())[0])
        top4 = utils.predict_customer(example_user).head(4)
        html(f'<div class="muted" style="margin-bottom:8px">Top products for example test customer '
             f'#{example_user} (model ranking score)</div>')
        html('<div class="product-grid" style="grid-template-columns:repeat(auto-fill,minmax(120px,1fr))">' +
             "".join(utils.product_card(r.product_name, r.department, f"score {r.score:.2f}")
                     for r in top4.itertuples()) + "</div>")
        st.page_link("views/predictions.py", label="View details", icon=":material/arrow_forward:")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
html(f'<div class="footer"><span><span class="dot"></span>Data: Instacart Market Basket Analysis '
     f'(Zenodo 2654444) · {fmt_num(kpis["kpis"]["prior_items"])} purchased items processed with PySpark</span>'
     f'<span>Grocery Intelligence · Big Data & Machine Learning</span></div>')
