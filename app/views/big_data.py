"""Big Data Analysis - interactive versions of the PySpark results."""

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import utils
from utils import BRAND, OTHER_GREY, SEQUENTIAL, SERIES, fmt_num, fmt_pct, html

utils.page_header("Big Data Analysis",
                  "PySpark results on the full dataset — products, reorders, customers, time and baskets")
html('<div class="gold-rule"></div>')

kpis = utils.load_kpis()
product_stats = utils.load_table("product_stats")
dept_stats = utils.load_table("department_stats")
aisle_stats = utils.load_table("aisle_stats")
departments = sorted(dept_stats["department"])

tabs = st.tabs(["Product Demand", "Reorder Analysis", "Customer Behaviour", "Shopping Times",
                "Market Basket", "Data Quality"])


def hbar(df, label_col, value_col, color, hover_fmt, height=None, text_fmt=None):
    """Horizontal bar chart, largest at the top."""
    d = df.iloc[::-1]
    if label_col == "product_name":     # presentation only: '🍌 Banana'
        labels = [utils.with_emoji(n, dep, 42) for n, dep in zip(d[label_col], d["department"])]
    else:
        labels = d[label_col].map(lambda t: utils.short(t, 42))
    fig = go.Figure(go.Bar(
        x=d[value_col], y=labels, orientation="h",
        marker_color=color, customdata=d[label_col],
        text=d[value_col].map(text_fmt) if text_fmt else None, textposition="outside",
        textfont=dict(color=BRAND["muted"], size=11),
        hovertemplate="%{customdata}<br>" + hover_fmt + "<extra></extra>"))
    if text_fmt and len(d):
        fig.update_xaxes(range=[0, d[value_col].max() * 1.18])   # room for the value labels
    utils.show_chart(fig, height=height or max(300, 26 * len(df) + 60), legend=False)


# ---------------------------------------------------------------------------
# 1. Product demand
# ---------------------------------------------------------------------------
with tabs[0]:
    a, b, c = st.columns([1, 1, 1])
    dept = a.selectbox("Department", ["All departments"] + departments, key="pd_dept")
    aisle_options = ["All aisles"] + sorted(
        aisle_stats.loc[(aisle_stats["department"] == dept) | (dept == "All departments"), "aisle"].unique())
    aisle = b.selectbox("Aisle", aisle_options, key="pd_aisle")
    top_n = c.slider("Number of products", 5, 30, 10, key="pd_n")

    filtered = product_stats
    if dept != "All departments":
        filtered = filtered[filtered["department"] == dept]
    if aisle != "All aisles":
        filtered = filtered[filtered["aisle"] == aisle]

    col1, col2 = st.columns([1.4, 1])
    with col1, st.container(border=True):
        utils.section_title(f"Top {top_n} most purchased products", "cart", f"{len(filtered):,} products in filter")
        hbar(filtered.head(top_n), "product_name", "purchases", SERIES[0], "%{x:,} purchases",
             text_fmt=fmt_num)
    with col2, st.container(border=True):
        utils.section_title("Least purchased products", "chart", "bought at least once")
        least = filtered.tail(top_n).sort_values("purchases")
        st.dataframe(least[["product_name", "aisle", "purchases"]].assign(
                         product_name=[utils.with_emoji(n, dep) for n, dep in zip(least["product_name"], least["department"])]),
                     hide_index=True, use_container_width=True, height=min(420, 36 * top_n + 40))

    col1, col2 = st.columns(2)
    with col1, st.container(border=True):
        utils.section_title("Purchases by department", "pie")
        d = dept_stats.copy()
        d["color"] = [SERIES[0] if dept in ("All departments", x) else OTHER_GREY for x in d["department"]]
        d = d.iloc[::-1]
        fig = go.Figure(go.Bar(x=d["purchases"], y=[f"{utils.department_emoji(x)} {x}" for x in d["department"]],
                               orientation="h", marker_color=d["color"],
                               customdata=d["share_pct"],
                               hovertemplate="%{y}: %{x:,} items (%{customdata}%)<extra></extra>"))
        utils.show_chart(fig, height=560, legend=False)
    with col2, st.container(border=True):
        scope = "all departments" if dept == "All departments" else dept
        utils.section_title("Top aisles", "basket", scope)
        a_df = aisle_stats if dept == "All departments" else aisle_stats[aisle_stats["department"] == dept]
        hbar(a_df.head(15), "aisle", "purchases", SERIES[2], "%{x:,} items", height=560)

# ---------------------------------------------------------------------------
# 2. Reorder analysis
# ---------------------------------------------------------------------------
with tabs[1]:
    k = kpis["kpis"]
    c1, c2, c3 = st.columns(3)
    c1.markdown(utils.kpi_card("Overall reorder rate", fmt_pct(k["reorder_rate_all"]), "repeat",
                               "all prior items"), unsafe_allow_html=True)
    c2.markdown(utils.kpi_card("Excluding first orders", fmt_pct(k["reorder_rate_orders_2_plus"]), "repeat",
                               "a first order cannot contain reorders"), unsafe_allow_html=True)
    best = dept_stats.sort_values("reorder_rate").iloc[-1]
    c3.markdown(utils.kpi_card("Most loyal department", best["department"].title(), "star",
                               f"reorder rate {fmt_pct(best['reorder_rate'])}"), unsafe_allow_html=True)
    st.write("")

    col1, col2 = st.columns(2)
    with col1, st.container(border=True):
        utils.section_title("Reorder rate by department", "repeat")
        d = dept_stats.sort_values("reorder_rate")
        fig = go.Figure(go.Bar(x=d["reorder_rate"], y=[f"{utils.department_emoji(x)} {x}" for x in d["department"]],
                               orientation="h", marker_color=SERIES[2],
                               hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
        fig.add_vline(x=k["reorder_rate_all"], line_dash="dash", line_color=SERIES[0],
                      annotation_text=f"overall {fmt_pct(k['reorder_rate_all'])}",
                      annotation_font_color=BRAND["cream"])
        fig.update_xaxes(tickformat=".0%")
        utils.show_chart(fig, height=560, legend=False)
    with col2, st.container(border=True):
        utils.section_title("Most and least reordered products", "star")
        min_p = st.slider("Minimum purchases (so rates are reliable)", 100, 20000, 1000, step=100)
        which = st.radio("Show", ["Highest reorder rate", "Lowest reorder rate"], horizontal=True)
        reliable = product_stats[product_stats["purchases"] >= min_p]
        if reliable.empty:
            st.info("No products reach this minimum. Lower the slider.")
        else:
            pick = reliable.nlargest(12, "reorder_rate") if which.startswith("Highest") else reliable.nsmallest(12, "reorder_rate")
            hbar(pick, "product_name", "reorder_rate", SERIES[0] if which.startswith("Highest") else SERIES[4],
                 "reorder rate %{x:.1%}", height=440, text_fmt=lambda v: f"{v:.0%}")

    col1, col2 = st.columns(2)
    with col1, st.container(border=True):
        utils.section_title("Reorder behaviour by shopping history", "chart")
        r = utils.load_table("reorder_by_order_number")
        fig = go.Figure(go.Scatter(x=r["order_number"], y=r["reorder_rate"], mode="lines",
                                   line=dict(color=SERIES[0], width=2.5),
                                   customdata=r["items"], hovertemplate="Order %{x}: %{y:.1%} reordered "
                                   "(%{customdata:,} items)<extra></extra>"))
        fig.update_xaxes(title="Customer's order number (1 = first)")
        fig.update_yaxes(title="Reorder rate", tickformat=".0%")
        utils.show_chart(fig, height=300, legend=False)
    with col2, st.container(border=True):
        utils.section_title("Reorder rate by add-to-cart position", "cart")
        r = utils.load_table("reorder_by_cart_position")
        fig = go.Figure(go.Scatter(x=r["add_to_cart_order"], y=r["reorder_rate"], mode="lines+markers",
                                   line=dict(color=SERIES[1], width=2.5), marker=dict(size=6),
                                   hovertemplate="Position %{x}: %{y:.1%}<extra></extra>"))
        fig.update_xaxes(title="Position in cart")
        fig.update_yaxes(title="Reorder rate", tickformat=".0%")
        utils.show_chart(fig, height=300, legend=False)

# ---------------------------------------------------------------------------
# 3. Customer behaviour
# ---------------------------------------------------------------------------
with tabs[2]:
    k = kpis["kpis"]
    cols = st.columns(4)
    cards = [("Unique customers", fmt_num(k["unique_customers"]), "users", "all eval sets"),
             ("Avg. orders per customer", f"{k['avg_orders_per_customer']:.1f}", "cart", "including the latest order"),
             ("Avg. basket size", f"{k['avg_basket_size']:.1f}", "basket", f"median {k['median_basket_size']} items"),
             ("Prior orders analysed", fmt_num(k["prior_orders_with_items"]), "chart", "with product details")]
    for col, card in zip(cols, cards):
        col.markdown(utils.kpi_card(*card), unsafe_allow_html=True)
    st.write("")

    col1, col2 = st.columns(2)
    with col1, st.container(border=True):
        utils.section_title("Basket size distribution", "basket")
        basket = utils.load_table("basket_size_distribution")
        max_size = st.slider("Show baskets up to", 10, int(basket["basket_size"].max()), 50, key="bs")
        b = basket[basket["basket_size"] <= max_size]
        fig = go.Figure(go.Bar(x=b["basket_size"], y=b["count"], marker_color=SERIES[0],
                               hovertemplate="%{x} items: %{y:,} orders<extra></extra>"))
        fig.update_xaxes(title="Items in order")
        fig.update_yaxes(title="Orders")
        utils.show_chart(fig, height=300, legend=False)
    with col2, st.container(border=True):
        utils.section_title("Orders per customer", "users")
        opc = utils.load_table("orders_per_customer_distribution")
        fig = go.Figure(go.Bar(x=opc["n_orders"], y=opc["count"], marker_color=SERIES[1],
                               hovertemplate="%{x} orders: %{y:,} customers<extra></extra>"))
        fig.update_xaxes(title="Number of orders (dataset includes 4–100)")
        fig.update_yaxes(title="Customers")
        utils.show_chart(fig, height=360, legend=False)

    col1, col2 = st.columns(2)
    with col1, st.container(border=True):
        utils.section_title("Days between consecutive orders", "clock")
        days = utils.load_table("days_between_orders_distribution")
        colors = [SERIES[4] if d == 30 else SERIES[1] for d in days["days_since_prior_order"]]
        fig = go.Figure(go.Bar(x=days["days_since_prior_order"], y=days["count"], marker_color=colors,
                               hovertemplate="%{x} days: %{y:,} orders<extra></extra>"))
        fig.update_xaxes(title="Days since previous order (30 = 30 or more)")
        fig.update_yaxes(title="Orders")
        utils.show_chart(fig, height=300, legend=False)
    with col2, st.container(border=True):
        utils.section_title("Shopping-frequency groups", "users", "rule-based, not a learned model")
        cad = utils.load_table("shopper_cadence_groups")
        st.dataframe(cad.rename(columns={"cadence_group": "group"}), hide_index=True, use_container_width=True)
        html('<div class="muted">Customers are grouped by their average days between orders. Because gaps '
             'are capped at 30 days, the "3+ weeks" group includes monthly and rarer shoppers.</div>')

# ---------------------------------------------------------------------------
# 4. Shopping times
# ---------------------------------------------------------------------------
with tabs[3]:
    ddh = utils.load_table("items_by_department_day_hour")
    dept_t = st.selectbox("Department", ["All departments"] + departments, key="t_dept")
    data = ddh if dept_t == "All departments" else ddh[ddh["department"] == dept_t]
    grid = data.pivot_table(index="order_dow", columns="order_hour_of_day", values="items",
                            aggfunc="sum").reindex(index=range(7), columns=range(24)).fillna(0)

    with st.container(border=True):
        utils.section_title(f"Items purchased by day and hour — {dept_t.lower()}", "clock")
        fig = go.Figure(go.Heatmap(z=grid.values, x=[f"{h:02d}" for h in grid.columns],
                                   y=[f"Day {d}" for d in grid.index],
                                   colorscale=[[i / 5, c] for i, c in enumerate(SEQUENTIAL)],
                                   hovertemplate="%{y}, %{x}:00 — %{z:,.0f} items<extra></extra>",
                                   colorbar=dict(title="Items", tickfont=dict(color=BRAND["muted"]))))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title="Hour of day")
        utils.show_chart(fig, height=330, legend=False)
        peak = grid.stack().idxmax()
        html(f'<div class="muted">Peak: Day {peak[0]} at {peak[1]:02d}:00. Instacart did not document which '
             f'day number is Sunday.</div>')

    col1, col2 = st.columns(2)
    by_day = data.groupby("order_dow")["items"].sum()
    by_hour = data.groupby("order_hour_of_day")["items"].sum()
    with col1, st.container(border=True):
        utils.section_title("Items by day of week", "chart")
        fig = go.Figure(go.Bar(x=[f"Day {d}" for d in by_day.index], y=by_day.values, marker_color=SERIES[0],
                               hovertemplate="%{x}: %{y:,} items<extra></extra>"))
        utils.show_chart(fig, height=280, legend=False)
    with col2, st.container(border=True):
        utils.section_title("Items by hour of day", "clock")
        fig = go.Figure(go.Scatter(x=by_hour.index, y=by_hour.values, mode="lines+markers",
                                   line=dict(color=SERIES[1], width=2.5), marker=dict(size=6),
                                   hovertemplate="%{x}:00 — %{y:,} items<extra></extra>"))
        fig.update_xaxes(title="Hour", dtick=2)
        utils.show_chart(fig, height=280, legend=False)

# ---------------------------------------------------------------------------
# 5. Market basket
# ---------------------------------------------------------------------------
def market_basket_tab():
    rules = utils.load_table("mba_rules")
    itemsets = utils.load_table("mba_itemsets")
    mba = kpis.get("mba", {})
    html(f'<div class="muted">FP-Growth (Spark MLlib) on {fmt_num(mba.get("n_baskets", 0))} baskets · '
         f'min support {mba.get("min_support")} · min confidence {mba.get("min_confidence")} · '
         f'{fmt_num(len(itemsets))} frequent combinations · {fmt_num(len(rules))} rules</div>')
    st.write("")
    if rules.empty:
        st.warning("FP-Growth found no rules at these thresholds.")
        return

    c1, c2, c3 = st.columns(3)
    min_lift = c1.slider("Minimum lift", 0.0, float(math.ceil(rules["lift"].max())), 1.0, 0.1)
    min_conf = c2.slider("Minimum confidence", 0.0, float(rules["confidence"].max()), 0.05, 0.01)
    only_pairs = c3.toggle("Only one-product → one-product rules", value=True)
    shown = rules[(rules["lift"] >= min_lift) & (rules["confidence"] >= min_conf)]
    if only_pairs:
        shown = shown[~shown["antecedent_ids"].astype(str).str.contains(r"\|")
                      & ~shown["consequent_ids"].astype(str).str.contains(r"\|")]

    col1, col2 = st.columns([1.1, 1])
    with col1, st.container(border=True):
        utils.section_title("Product relationship network", "network", f"top {min(25, len(shown))} rules by lift")
        top_rules = shown.head(25)
        if top_rules.empty:
            st.info("No rules match these filters.")
        else:
            nodes = pd.unique(pd.concat([top_rules["antecedent_names"], top_rules["consequent_names"]]))
            purchases = dict(zip(product_stats["product_name"], product_stats["purchases"]))
            # simple circular layout (easy to read and explain)
            pos = {n: (math.cos(2 * math.pi * i / len(nodes)), math.sin(2 * math.pi * i / len(nodes)))
                   for i, n in enumerate(nodes)}
            fig = go.Figure()
            max_lift = top_rules["lift"].max()
            for r in top_rules.itertuples():
                a, b = pos[r.antecedent_names], pos[r.consequent_names]
                fig.add_trace(go.Scatter(x=[a[0], b[0]], y=[a[1], b[1]], mode="lines", hoverinfo="skip",
                                         line=dict(color=BRAND["brass"], width=0.8 + 4 * r.lift / max_lift),
                                         opacity=0.75))
            sizes = [purchases.get(n, 1) for n in nodes]
            biggest = max(sizes)
            fig.add_trace(go.Scatter(
                x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text",
                marker=dict(size=[14 + 30 * math.sqrt(s / biggest) for s in sizes], color=SERIES[2],
                            line=dict(color=BRAND["surface"], width=2)),
                text=[utils.short(n, 22) for n in nodes], textposition="top center",
                textfont=dict(size=10, color=BRAND["cream"]),
                customdata=sizes, hovertext=nodes,
                hovertemplate="%{hovertext}<br>%{customdata:,} purchases<extra></extra>"))
            fig.update_xaxes(visible=False, range=[-1.45, 1.45])
            fig.update_yaxes(visible=False, range=[-1.3, 1.35], scaleanchor="x")
            utils.show_chart(fig, height=520, legend=False)
            html('<div class="muted">Circle size = product popularity · line width = lift</div>')
    with col2, st.container(border=True):
        utils.section_title("Frequently bought with…", "basket")
        all_products = sorted(set(rules["antecedent_names"]) - {n for n in rules["antecedent_names"] if " + " in n})
        product = st.selectbox("Choose a product", all_products) if all_products else None
        if product:
            partners = rules[rules["antecedent_names"] == product].sort_values("confidence", ascending=False)
            hbar(partners.head(8), "consequent_names", "confidence", SERIES[0],
                 "confidence %{x:.1%}", height=320, text_fmt=lambda v: f"{v:.0%}")
            html(f'<div class="muted">Of the orders containing <b>{product}</b>, the share that also '
                 'contain each product (confidence).</div>')

    with st.container(border=True):
        utils.section_title("Association rules", "chart", f"{len(shown):,} rules match the filters")
        st.dataframe(
            shown[["antecedent_names", "consequent_names", "support", "confidence", "lift"]].rename(
                columns={"antecedent_names": "If a basket contains…", "consequent_names": "…it also contains"}),
            hide_index=True, use_container_width=True, height=360,
            column_config={"support": st.column_config.NumberColumn(format="%.4f"),
                           "confidence": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1),
                           "lift": st.column_config.NumberColumn(format="%.2f")})

with tabs[4]:
    market_basket_tab()

# ---------------------------------------------------------------------------
# 6. Data quality (from the preprocessing notebook)
# ---------------------------------------------------------------------------
with tabs[5]:
    html('<div class="muted">Checks run with PySpark on the original files before cleaning. '
         'The raw CSVs were never modified.</div>')
    col1, col2 = st.columns(2)
    for col, (title, name) in zip([col1, col2, col1, col2, col1, col2], [
            ("Tables and sizes", "01_table_overview"),
            ("Before vs after cleaning", "02_quality_before_after"),
            ("Relationship checks (Spark SQL)", "02_relationship_checks"),
            ("Validity rules", "02_validity_checks"),
            ("Cleaning log", "02_cleaning_log"),
            ("Duplicates", "02_duplicates")]):
        with col, st.container(border=True):
            utils.section_title(title, "shield")
            if utils.table_exists(name):
                st.dataframe(utils.load_table(name), hide_index=True, use_container_width=True)
            else:
                st.info(f"{name}.csv not found.")
    with st.container(border=True):
        utils.section_title("Data dictionary", "chart")
        st.dataframe(utils.load_table("02_data_dictionary"), hide_index=True, use_container_width=True)
