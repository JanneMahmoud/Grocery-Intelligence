"""
utils.py
--------
Shared helpers for every page of the Streamlit app:
  * loading the prepared tables / model (cached, so filters stay fast)
  * the grocery theme for Plotly charts
  * small HTML pieces (KPI cards, section titles, product cards)
  * images with a styled fallback when a photo is missing
"""

import base64
import functools
import json
import re
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src import explainability as xai  # noqa: E402
from src import model_training as mt  # noqa: E402
from src.config import (  # noqa: E402
    BRAND, FIGURES_DIR, MODELS_DIR, OTHER_GREY, SEQUENTIAL, SERIES, TABLES_DIR, get_spark,
)

ASSETS_DIR = APP_DIR / "assets"
DAY_LABELS = {i: f"Day {i}" for i in range(7)}

# ===========================================================================
# Loading data (cached)
# ===========================================================================
MISSING_MSG = ("**{name}** was not found in `{folder}`.\n\n"
               "Run the notebooks first: `notebooks/01_big_data_analysis.py` "
               "(Big Data tables) and `notebooks/02_machine_learning.py` (model).")


def stop_missing(path):
    st.error(MISSING_MSG.format(name=path.name, folder=path.parent.relative_to(PROJECT_ROOT)))
    st.stop()


@st.cache_data(show_spinner=False)
def _read_csv(path_str):
    return pd.read_csv(path_str)


def load_table(name, folder=TABLES_DIR):
    """Read outputs/tables/<name>.csv once and keep it in memory."""
    path = folder / f"{name}.csv"
    if not path.exists():
        stop_missing(path)
    return _read_csv(str(path)).copy()


def table_exists(name):
    return (TABLES_DIR / f"{name}.csv").exists()


@st.cache_data(show_spinner=False)
def load_json(path_str):
    with open(path_str) as f:
        return json.load(f)


def load_kpis():
    path = TABLES_DIR / "kpis.json"
    if not path.exists():
        stop_missing(path)
    return load_json(str(path))


@st.cache_resource(show_spinner="Loading the trained model…")
def load_model_bundle():
    """Pipeline + metadata + test customers + SHAP explainer (loaded once per server)."""
    needed = [MODELS_DIR / "reorder_pipeline", MODELS_DIR / "model_metadata.json",
              MODELS_DIR / "app_customers.parquet", MODELS_DIR / "shap_background.parquet"]
    for path in needed:
        if not path.exists():
            return None, f"Missing file: models/{path.name}. Run notebooks/02_machine_learning.py."

    get_spark()                          # the saved Spark ML pipeline needs a Spark session
    pipeline = mt.load_pipeline(needed[0])
    metadata = load_json(str(needed[1]))
    customers = pd.read_parquet(needed[2])
    background = pd.read_parquet(needed[3])

    # Schema check: the app must give the model EXACTLY the training columns
    features = metadata["numeric_features"] + metadata["categorical_features"]
    trained_on = mt.input_features(pipeline)
    missing_cols = [c for c in features if c not in customers.columns]
    if trained_on != features or missing_cols:
        return None, ("Feature schema mismatch between the saved model and the app data. "
                      "Re-run notebooks/02_machine_learning.py.")

    explainer = xai.make_explainer(pipeline, background[features])
    return {"pipeline": pipeline, "meta": metadata, "customers": customers,
            "features": features, "explainer": explainer}, None


def model_bundle_or_stop():
    bundle, error = load_model_bundle()
    if error:
        st.error(error)
        st.stop()
    return bundle


@st.cache_data(show_spinner=False)
def predict_customer(user_id):
    """Score every previously bought product of one customer (sorted, best first)."""
    bundle, _ = load_model_bundle()
    rows = bundle["customers"][bundle["customers"]["user_id"] == user_id].copy()
    if rows.empty:
        return rows
    rows["score"] = mt.positive_scores(bundle["pipeline"], rows[bundle["features"]])
    rows["predicted"] = (rows["score"] >= bundle["meta"]["threshold"]).astype(int)
    rows = rows.sort_values("score", ascending=False).reset_index(drop=True)
    rows["rank"] = rows.index + 1
    return rows


def explain_prediction(rows, product_id):
    """SHAP contributions for one product of one customer."""
    bundle = model_bundle_or_stop()
    one = rows[rows["product_id"] == product_id]
    shap_df = xai.shap_table(bundle["explainer"], bundle["pipeline"], one[bundle["features"]])
    return xai.explain_row(shap_df.iloc[0], one[bundle["features"]].iloc[0])


# ===========================================================================
# Formatting
# ===========================================================================
def fmt_num(x):
    """3421083 -> '3.42M', 206209 -> '206.2K', 12.3 -> '12.3'."""
    if x is None or pd.isna(x):
        return "–"
    if abs(x) >= 1e6:
        return f"{x / 1e6:.2f}M"
    if abs(x) >= 1e4:
        return f"{x / 1e3:.1f}K"
    if float(x).is_integer():
        return f"{int(x):,}"
    return f"{x:,.1f}"


def short(text, max_chars=38):
    """Shorten long product names for labels."""
    text = str(text)
    return text if len(text) <= max_chars else text[: max_chars - 1].rstrip() + "…"


def fmt_pct(x, digits=1):
    return "–" if x is None or pd.isna(x) else f"{100 * x:.{digits}f}%"


# ===========================================================================
# Styling
# ===========================================================================
def load_css():
    css = (APP_DIR / "style.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def style_fig(fig, height=320, legend=True, margin=None):
    """Apply the dark grocery theme to any Plotly figure."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color=BRAND["cream"], size=12),
        margin=margin or dict(l=10, r=10, t=30, b=10),
        colorway=SERIES,
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(color=BRAND["muted"])),
        hoverlabel=dict(bgcolor="#2E2C27", bordercolor=BRAND["brass"], font=dict(color=BRAND["cream"])),
    )
    fig.update_xaxes(gridcolor="#36332D", zerolinecolor="#36332D", linecolor="#4A463E",
                     tickfont=dict(color=BRAND["muted"]), title_font=dict(color=BRAND["muted"]))
    fig.update_yaxes(gridcolor="#36332D", zerolinecolor="#36332D", linecolor="#4A463E",
                     tickfont=dict(color=BRAND["muted"]), title_font=dict(color=BRAND["muted"]))
    return fig


def show_chart(fig, height=320, legend=True, key=None):
    st.plotly_chart(style_fig(fig, height, legend), use_container_width=True,
                    config={"displayModeBar": False}, key=key)


# Simple line icons (24x24, stroke = currentColor)
ICONS = {
    "cart": '<circle cx="9" cy="20" r="1.5"/><circle cx="18" cy="20" r="1.5"/><path d="M2 3h3l2.7 12.4a2 2 0 0 0 2 1.6h7.6a2 2 0 0 0 2-1.5L21 8H6"/>',
    "users": '<circle cx="9" cy="8" r="3.5"/><path d="M2.5 20a6.5 6.5 0 0 1 13 0"/><path d="M16 4.5a3.5 3.5 0 0 1 0 7M18 14a6 6 0 0 1 3.5 6"/>',
    "basket": '<path d="M3 10h18l-2 10H5L3 10z"/><path d="M7 10l4-6M17 10l-4-6M9 14v3M12 14v3M15 14v3"/>',
    "repeat": '<path d="M17 2l3 3-3 3"/><path d="M4 11V9a4 4 0 0 1 4-4h12"/><path d="M7 22l-3-3 3-3"/><path d="M20 13v2a4 4 0 0 1-4 4H4"/>',
    "bulb": '<path d="M9 18h6M10 21h4"/><path d="M12 3a6 6 0 0 0-3.5 10.9c.6.5 1 1.2 1 2.1h5c0-.9.4-1.6 1-2.1A6 6 0 0 0 12 3z"/>',
    "chart": '<path d="M3 3v18h18"/><path d="M7 15l4-5 3 3 5-7"/>',
    "pie": '<path d="M21 12A9 9 0 1 1 12 3v9z"/><path d="M15 3.3A9 9 0 0 1 20.7 9H15z"/>',
    "brain": '<path d="M9 3a3 3 0 0 0-3 3 3 3 0 0 0-2 5 3 3 0 0 0 2 5 3 3 0 0 0 6 2V5a2 2 0 0 0-3-2z"/><path d="M15 3a3 3 0 0 1 3 3 3 3 0 0 1 2 5 3 3 0 0 1-2 5 3 3 0 0 1-6 2"/>',
    "star": '<path d="M12 3l2.8 5.7 6.2.9-4.5 4.4 1 6.2L12 17.3 6.5 20.2l1-6.2L3 9.6l6.2-.9z"/>',
    "network": '<circle cx="12" cy="12" r="3"/><circle cx="4" cy="5" r="2"/><circle cx="20" cy="5" r="2"/><circle cx="5" cy="19" r="2"/><circle cx="19" cy="19" r="2"/><path d="M6 6.5l4 3.5M18 6.5l-4 3.5M6.5 17.5l3.5-3.5M17.5 17.5L14 14"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    "check": '<path d="M20 6L9 17l-5-5"/>',
    "shield": '<path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/>',
}


def icon(name, size=22):
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')


def page_header(title, subtitle):
    st.markdown(f'<div class="page-header"><h1>{title}</h1><p>{subtitle}</p></div>',
                unsafe_allow_html=True)


def section_title(text, icon_name=None, note=None):
    ic = f'<span class="sec-icon">{icon(icon_name, 20)}</span>' if icon_name else ""
    nt = f'<span class="sec-note">{note}</span>' if note else ""
    st.markdown(f'<div class="section-title"><div class="sec-head">{ic}<span>{text}</span></div>{nt}</div>',
                unsafe_allow_html=True)


def kpi_card(label, value, icon_name, note=""):
    # Words (e.g. "Every 2–3 weeks") get a smaller font than numbers
    size_class = "kpi-value text" if any(c.isalpha() for c in str(value).replace("K", "").replace("M", "")) else "kpi-value"
    return (f'<div class="kpi-card"><div class="kpi-icon">{icon(icon_name, 34)}</div>'
            f'<div><div class="kpi-label">{label}</div><div class="{size_class}">{value}</div>'
            f'<div class="kpi-note">{note}</div></div></div>')


def insight_card(title, text):
    return (f'<div class="kpi-card insight"><div class="kpi-icon">{icon("bulb", 30)}</div>'
            f'<div><div class="insight-title">{title}</div><div class="insight-text">{text}</div></div></div>')


def html(content):
    st.markdown(content, unsafe_allow_html=True)


# ===========================================================================
# Images
# ===========================================================================
# Department -> photo file in app/assets (see app/assets/IMAGE_GUIDE.md)
DEPARTMENT_IMAGES = {
    "produce": "dept_produce.jpg",
    "dairy eggs": "dept_dairy_eggs.jpg",
    "bakery": "dept_bakery.jpg",
    "snacks": "dept_snacks.jpg",
    "beverages": "dept_beverages.jpg",
    "frozen": "dept_frozen.jpg",
    "pantry": "dept_pantry.jpg",
    "deli": "dept_deli.jpg",
    "meat seafood": "dept_meat_seafood.jpg",
    "breakfast": "dept_breakfast.jpg",
}
DEFAULT_PRODUCT_IMAGE = "dept_default.jpg"


@st.cache_data(show_spinner=False)
def image_data_uri(filename):
    """Return a base64 data URI for an image in app/assets, or None if it is missing."""
    path = ASSETS_DIR / filename
    if not path.exists():
        return None
    mime = {"svg": "image/svg+xml", "png": "image/png"}.get(path.suffix[1:].lower(), "image/jpeg")
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def image_tag(filename, css_class="", alt="", fallback_text=""):
    """<img> for a local asset; a styled placeholder block if the photo is not there yet."""
    uri = image_data_uri(filename)
    if uri:
        return f'<img class="{css_class}" src="{uri}" alt="{alt}">'
    return f'<div class="{css_class} img-fallback"><span>{fallback_text}</span></div>'


def department_image(department, css_class="product-img"):
    filename = DEPARTMENT_IMAGES.get(str(department).lower())
    if filename is None or image_data_uri(filename) is None:
        filename = DEFAULT_PRODUCT_IMAGE
    return image_tag(filename, css_class, alt=str(department), fallback_text=str(department).title())


# ===========================================================================
# Product emojis (presentation only: names and data are never changed)
# ===========================================================================
# Two rule lists of (regex, emoji). TYPE words name what the product IS
# ("yogurt", "juice", "bread"); ITEM words are ingredients/flavours
# ("strawberry", "banana"). A type word wins over an item word, so
# "Strawberry Yogurt" -> yogurt and "Apple Juice" -> juice. Within a list the
# word that ENDS last in the name wins (English names end with the main noun),
# and on a tie the longer phrase wins ("peanut butter" beats "butter").
TYPE_EMOJI_RULES = [
    (r"sparkling water|mineral water|spring water|\bwater\b|seltzer", "💧"),
    (r"half (?:and|&) half|\bcreamer\b", "🥛"),
    (r"\bmilk\b|almondmilk|oatmilk|soymilk", "🥛"), (r"yogh?urts?|\bskyr\b|\bkefir\b", "🥣"),
    (r"\bcheeses?\b|cheddar|mozzarella|parmesan|\bbrie\b|\bfeta\b|string cheese", "🧀"),
    (r"\bbutter\b", "🧈"), (r"peanut butter|almond butter", "🥜"),
    (r"\beggs?\b", "🥚"),
    (r"\bbread\b|\bloaf\b|baguette|\bbuns?\b|\brolls?\b|english muffins?", "🍞"),
    (r"\bbagels?\b", "🥯"), (r"croissants?", "🥐"), (r"tortillas?|\bwraps?\b|\bpita\b|naan", "🫓"),
    (r"cereal|granola|oatmeal|\boats\b|muesli|cheerios|corn flakes|toast crunch|krispies|\bchex\b|lucky charms", "🥣"),
    (r"\bjuice\b|lemonade", "🧃"), (r"\bsoda\b|\bcola\b|smoothie|\bbeverage\b|\bdrinks?\b", "🥤"),
    (r"\bcoffee\b|espresso|cold brew", "☕"), (r"\btea\b|kombucha|matcha", "🍵"),
    (r"\bbeer\b|\bale\b|\blager\b", "🍺"), (r"\bwine\b", "🍷"),
    (r"ice cream|gelato|frozen yogurt", "🍨"), (r"\bcookies?\b", "🍪"),
    (r"\bcakes?\b|cheesecakes?", "🍰"), (r"cupcakes?|muffins?", "🧁"), (r"\bpie\b", "🥧"),
    (r"donuts?|doughnuts?", "🍩"), (r"chocolate", "🍫"), (r"candy|gummies|gummy", "🍬"),
    (r"popcorn", "🍿"), (r"pretzels?", "🥨"), (r"\bchips\b|\bcrisps\b", "🥔"),
    (r"crackers?", "🍘"), (r"\bbars?\b", "🍫"),
    (r"\bpasta\b|spaghetti|penne|macaroni|fusilli|rigatoni|linguine|ravioli|tortellini|gnocchi|lasagna", "🍝"),
    (r"\brice\b", "🍚"), (r"noodles?|ramen", "🍜"), (r"\bpizza\b", "🍕"),
    (r"\bsoup\b|\bbroth\b|\bstock\b", "🍲"), (r"\bsalsa\b|\bsauce\b|ketchup|mustard|mayonnaise|\bmayo\b|dressing", "🥫"),
    (r"hummus|\bdip\b|guacamole", "🫙"), (r"\bhoney\b", "🍯"), (r"\boil\b", "🫒"),
    (r"\bsalt\b|black pepper|peppercorns?|seasoning|\bspices?\b|powder|cumin|nutmeg|cinnamon|paprika|oregano", "🧂"),
    (r"\bsandwich\b", "🥪"), (r"\bburritos?\b|\btacos?\b", "🌯"),
    (r"paper towels?(?: rolls?)?|\btowels?(?: rolls?)?\b|toilet paper|bath tissue|tissues?|napkins?", "🧻"),
    (r"detergent|\bsoap\b|dish|cleaner|wipes", "🧼"), (r"diapers?", "👶"),
    (r"toothpaste|toothbrush", "🪥"), (r"shampoo|razors?|conditioner|lotion|deodorant|body wash|\bmask\b|serum|cleanser|eyeliner|mascara|lipstick|bandages|vitamins?|supplements?|enzymes", "🧴"),
    (r"\bdog\b|\bcat\b|\bpet\b", "🐾"), (r"batter(y|ies)", "🔋"), (r"trash bags?|garbage bags?", "🗑️"),
    (r"baby food|\bformula\b", "🍼"),
]
ITEM_EMOJI_RULES = [
    (r"bananas?", "🍌"), (r"strawberr(?:y|ies)", "🍓"),
    (r"blueberr(?:y|ies)|raspberr(?:y|ies)|blackberr(?:y|ies)|\bberries\b", "🫐"),
    (r"\bgrapes?\b", "🍇"), (r"\bapples?\b|honeycrisp|\bfuji\b|gala", "🍎"), (r"\bpears?\b", "🍐"),
    (r"peach(?:es)?|nectarines?|apricots?", "🍑"), (r"cherr(?:y|ies)", "🍒"),
    (r"lemons?", "🍋"), (r"\blimes?\b", "🍋"), (r"oranges?|clementines?|mandarins?|tangerines?|grapefruit", "🍊"),
    (r"mangos?|mangoes", "🥭"), (r"pineapples?", "🍍"), (r"watermelon", "🍉"), (r"cantaloupe|honeydew|melon", "🍈"),
    (r"kiwi", "🥝"), (r"coconut", "🥥"), (r"avocados?", "🥑"), (r"tomato(?:es)?", "🍅"),
    (r"cucumbers?", "🥒"), (r"zucchini|squash", "🥒"), (r"carrots?", "🥕"), (r"broccoli|cauliflower", "🥦"),
    (r"\bcorn\b", "🌽"), (r"bell peppers?|\bpeppers\b", "🫑"), (r"jalape[nñ]os?|\bchil(?:i|e|ies)\b", "🌶️"),
    (r"\bpotato(?:es)?\b", "🥔"), (r"sweet potato(?:es)?|\byams?\b", "🍠"), (r"onions?|shallots?|scallions?|leeks?", "🧅"),
    (r"garlic", "🧄"), (r"ginger", "🫚"), (r"mushrooms?", "🍄"),
    (r"spinach|\bkale\b|lettuce|romaine|arugula|greens|cabbage|celery|cilantro|parsley|\bbasil\b|\bmint\b|\bdill\b|asparagus|\bherbs?\b", "🥬"),
    (r"eggplant", "🍆"), (r"\bbeans?\b|chickpeas|lentils", "🫘"), (r"\bpeas\b|edamame", "🫛"),
    (r"peanuts?|almonds?|cashews?|walnuts?|pecans?|pistachios?|hazelnuts?|macadamias?|\bnuts?\b|trail mix", "🥜"), (r"sunflower|\bseeds\b|kernels", "🌻"),
    (r"chicken", "🍗"), (r"turkey", "🍗"), (r"\bbeef\b|steak|ground beef|\bpork\b|\blamb\b", "🥩"),
    (r"bacon", "🥓"), (r"sausages?|hot dogs?|franks", "🌭"), (r"\bham\b|salami|pepperoni|prosciutto", "🍖"),
    (r"salmon|tuna|\bfish\b|cod|tilapia|sardines", "🐟"), (r"shrimp|prawns?", "🍤"),
    (r"olives?", "🫒"), (r"\bsugar\b|\bflour\b", "🧂"), (r"\bmaple\b|\bsyrup\b", "🍯"),
    (r"vanilla", "🍦"), (r"\bcream\b", "🥛"),
]
DEPARTMENT_EMOJI = {
    "produce": "🥦", "dairy eggs": "🥛", "snacks": "🍿", "beverages": "🧃", "frozen": "🧊",
    "pantry": "🫙", "bakery": "🥖", "canned goods": "🥫", "deli": "🥪", "dry goods pasta": "🍝",
    "household": "🧽", "meat seafood": "🥩", "breakfast": "🥣", "personal care": "🧴", "babies": "🍼",
    "international": "🌍", "alcohol": "🍷", "pets": "🐾", "missing": "🛒", "other": "🛍️", "bulk": "🌾",
}
_COMPILED_EMOJI_RULES = [[(re.compile(p, re.IGNORECASE), e) for p, e in rules]
                         for rules in (TYPE_EMOJI_RULES, ITEM_EMOJI_RULES)]


def department_emoji(department):
    return DEPARTMENT_EMOJI.get(str(department).lower(), "🛒")


@functools.lru_cache(maxsize=None)
def product_emoji(name, department=""):
    """Emoji that matches a product name (falls back to the department emoji)."""
    name = str(name)
    # "Tomato Sauce with Sea Salt": the words before " with " name the product, so try them first
    for text in dict.fromkeys([re.split(r"\s+with\s+", name, flags=re.IGNORECASE)[0], name]):
        for rules in _COMPILED_EMOJI_RULES:
            matches = [(m.end(), m.end() - m.start(), emoji)
                       for pattern, emoji in rules for m in pattern.finditer(text)]
            if matches:
                return max(matches)[2]
    return department_emoji(department)


def with_emoji(name, department="", max_chars=None):
    """'Banana' -> '🍌 Banana' (optionally shortened) for chart labels and tables."""
    text = short(name, max_chars) if max_chars else str(name)
    return f"{product_emoji(str(name), str(department))} {text}"


def product_card(name, department, score_text, footer="", highlight=False):
    cls = "product-card highlight" if highlight else "product-card"
    return (f'<div class="{cls}"><div class="product-emoji" role="img" aria-label="{name}">'
            f'{product_emoji(str(name), str(department))}</div>'
            f'<div class="product-name" title="{name}">{name}</div>'
            f'<div class="product-dept">{str(department).title()}</div>'
            f'<div class="product-score">{score_text}</div>'
            f'<div class="product-foot">{footer}</div></div>')


# ===========================================================================
# Sidebar (shared by all pages)
# ===========================================================================
def sidebar(pages, current=None):
    """Branded sidebar menu. `current` = the page returned by st.navigation."""
    if current is not None:
        index = [p.title for p in pages].index(current.title)
        # sidebar order: brand (1st), then the links -> current link is child number index + 2
        st.markdown(f"""<style>section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"]
            > div[data-testid="stElementContainer"]:nth-child({index + 2}) a {{
            background: linear-gradient(90deg, #A88A52, #8E7444); border-color: #C9A86A; }}
            section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"]
            > div[data-testid="stElementContainer"]:nth-child({index + 2}) a p,
            section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"]
            > div[data-testid="stElementContainer"]:nth-child({index + 2}) a span {{
            color: #1C1B18 !important; font-weight: 600; }}</style>""", unsafe_allow_html=True)
    with st.sidebar:
        html(f'<div class="brand">{image_tag("logo.svg", "brand-logo", "Grocery logo", "")}'
             f'<div class="brand-name">GROCERY</div><div class="brand-sub">Intelligence Platform</div></div>')
        for page in pages:
            st.page_link(page)
        html('<div class="sidebar-divider"></div>')
        html(image_tag("sidebar_produce.jpg", "sidebar-photo", "Fresh produce in a grocery bag", "Fresh produce"))
        html('<div class="sidebar-tagline">Smarter insights.<br>Better choices.</div>')
