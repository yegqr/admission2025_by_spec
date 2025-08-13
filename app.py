# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path

# -------------------------------- Config
st.set_page_config(page_title="Admissions 2025 — Dashboard", layout="wide")

# -------------------------------- Константи
GALUZ_MAP = {
    "A": "Освіта",
    "B": "Культура, мистецтво та гуманітарні науки",
    "C": "Соціальні науки, журналістика та інформація",
    "D": "Бізнес, адміністрування та право",
    "E": "Природничі науки, математика та статистика",
    "F": "Інформаційні технології",
    "G": "Інженерія, виробництво та будівництво",
    "H": "Сільське, лісове та рибне господарство",
    "I": "Охорона здоров’я",
    "J": "Сфера обслуговування",
    "K": "Воєнні науки, національна безпека, безпека державного кордону",
}

# -------------------------------- Завантаження
@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        st.error(f"CSV не знайдено за шляхом: {path}")
        st.stop()

    df = pd.read_csv(p, dtype=str)
    df.columns = [c.strip() for c in df.columns]

    required = [
        "Рік","Освітній рівень","ГАЛУЗЬ","КОД","СПЕЦІАЛЬНІСТЬ",
        "Область","Регіон","Усього заяв","Заяв на бюджет","Середній конкурсний бал",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        st.error("В таблиці бракує колонок: " + ", ".join(missing))
        st.stop()

    for c in ["Усього заяв", "Заяв на бюджет"]:
        df[c] = (
            df[c]
            .astype(str)
            .str.replace("\u00A0", " ", regex=False)
            .str.replace(" ", "", regex=False)
            .str.replace(",", ".", regex=False)
        )
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)

    sc = "Середній конкурсний бал"
    df[sc] = (
        df[sc]
        .astype(str)
        .str.replace("\u00A0", " ", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace(",", ".", regex=False)
    )
    df[sc] = pd.to_numeric(df[sc], errors="coerce")

    name_col = next(
        (c for c in df.columns if c.upper().startswith("ГАЛУЗЬ") and "НАЗ" in c.upper()),
        None,
    )
    if name_col:
        df["Галузь"] = df[name_col].fillna(df["ГАЛУЗЬ"].map(GALUZ_MAP))
    else:
        df["Галузь"] = df["ГАЛУЗЬ"].map(GALUZ_MAP).fillna(df["ГАЛУЗЬ"])

    return df

# -------------------------------- Утиліти метрик
def wmean(values: pd.Series, weights: pd.Series) -> float:
    v = pd.to_numeric(values, errors="coerce")
    w = pd.to_numeric(weights, errors="coerce")
    m = (~v.isna()) & (~w.isna()) & (w > 0)
    if m.sum() == 0:
        return np.nan
    return float((v[m] * w[m]).sum() / w[m].sum())

def _wm_series(df: pd.DataFrame, key_cols, value_col, weight_col, out_name):
    s = df.groupby(key_cols).apply(lambda d: wmean(d[value_col], d[weight_col]))
    s.name = out_name
    return s.reset_index()

def _top_oblast_share_strings(df: pd.DataFrame) -> pd.DataFrame:
    key = ["ГАЛУЗЬ", "КОД", "СПЕЦІАЛЬНІСТЬ"]
    g = df.groupby(key + ["Область"], as_index=False)["Усього заяв"].sum()
    g["__total"] = g.groupby(key)["Усього заяв"].transform("sum")
    g["__share"] = (g["Усього заяв"] / g["__total"]) * 100.0
    g = g.sort_values(key + ["__share"], ascending=[True, True, True, False])

    def _fmt(d: pd.DataFrame) -> str:
        rows = [f"{r['Область']} ({r['__share']:.0f}%)" for _, r in d.head(3).iterrows()]
        return ", ".join(rows) if rows else ""

    top = g.groupby(key).apply(_fmt).reset_index(name="ТОП області (частка заяв)")
    return top

def _geo_hhi(df: pd.DataFrame) -> pd.DataFrame:
    """HHI геоконцентрації по спеціальностях."""
    key = ["ГАЛУЗЬ", "КОД", "СПЕЦІАЛЬНІСТЬ"]
    g = df.groupby(key + ["Область"], as_index=False)["Усього заяв"].sum()
    g["__total"] = g.groupby(key)["Усього заяв"].transform("sum")
    share = (g["Усього заяв"] / g["__total"]).fillna(0.0)
    hhi = g.assign(__share2=share**2).groupby(key)["__share2"].sum().reset_index()
    hhi = hhi.rename(columns={"__share2": "ГеоHHI (0-1)"})
    hhi["Еф. кількість областей"] = np.where(hhi["ГеоHHI (0-1)"] > 0, 1.0 / hhi["ГеоHHI (0-1)"], np.nan)
    return hhi

def _popularity_index(df: pd.DataFrame, score_col: str, demand_col: str, out_col: str):
    """0-100: поєднує якість (бал) та попит (лог від заяв)."""
    if df.empty:
        df[out_col] = np.nan
        return df
    s_norm = ((df[score_col] - 120.0) / (200.0 - 120.0)).clip(0, 1)
    p95 = np.nanpercentile(df[demand_col], 95) if df[demand_col].notna().any() else 1.0
    d_norm = (np.log1p(df[demand_col]) / max(1e-9, np.log1p(p95))).clip(0, 1)
    df[out_col] = (0.5 * s_norm + 0.5 * d_norm) * 100.0
    return df

# -------------------------------- Агрегації (pandas 2.x-safe)
def specialty_agg(df: pd.DataFrame) -> pd.DataFrame:
    key = ["ГАЛУЗЬ", "КОД", "СПЕЦІАЛЬНІСТЬ"]
    sums = df.groupby(key, as_index=False).agg({"Усього заяв": "sum", "Заяв на бюджет": "sum"})
    wm_all = _wm_series(df, key, "Середній конкурсний бал", "Усього заяв", "Зважений бал (усі заявки)")
    wm_bud = _wm_series(df, key, "Середній конкурсний бал", "Заяв на бюджет", "Зважений бал (бюджет)")
    top_obl = _top_oblast_share_strings(df)
    hhi = _geo_hhi(df)

    out = (
        sums.merge(wm_all, on=key, how="left")
            .merge(wm_bud, on=key, how="left")
            .merge(top_obl, on=key, how="left")
            .merge(hhi, on=key, how="left")
    )
    out["Частка бюджетних, %"] = np.where(out["Усього заяв"] > 0, out["Заяв на бюджет"] / out["Усього заяв"] * 100.0, np.nan)
    out["Галузь"] = out["ГАЛУЗЬ"].map(GALUZ_MAP).fillna(out["ГАЛУЗЬ"])
    out["КОД (2 цифри)"] = out["КОД"].astype(str).str[:2]

    out = _popularity_index(out, "Зважений бал (усі заявки)", "Усього заяв", "Індекс Попит×Якість (0-100)")
    return out

def specialty_by_oblast(df: pd.DataFrame) -> pd.DataFrame:
    key = ["ГАЛУЗЬ", "КОД", "СПЕЦІАЛЬНІСТЬ", "Область", "Регіон"]
    sums = df.groupby(key, as_index=False).agg({"Усього заяв": "sum", "Заяв на бюджет": "sum"})
    wm_all = _wm_series(df, key, "Середній конкурсний бал", "Усього заяв", "Зважений бал (усі заявки)")
    wm_bud = _wm_series(df, key, "Середній конкурсний бал", "Заяв на бюджет", "Зважений бал (бюджет)")
    out = sums.merge(wm_all, on=key, how="left").merge(wm_bud, on=key, how="left")
    out["Частка бюджетних, %"] = np.where(out["Усього заяв"] > 0, out["Заяв на бюджет"] / out["Усього заяв"] * 100.0, np.nan)
    out["Галузь"] = out["ГАЛУЗЬ"].map(GALUZ_MAP).fillna(out["ГАЛУЗЬ"])
    out["КОД (2 цифри)"] = out["КОД"].astype(str).str[:2]
    return out

def oblast_agg(df: pd.DataFrame) -> pd.DataFrame:
    key = ["Область", "Регіон"]
    sums = df.groupby(key, as_index=False).agg({"Усього заяв": "sum", "Заяв на бюджет": "sum"})
    wm_all = _wm_series(df, key, "Середній конкурсний бал", "Усього заяв", "Зважений бал (усі заявки)")
    wm_bud = _wm_series(df, key, "Середній конкурсний бал", "Заяв на бюджет", "Зважений бал (бюджет)")
    out = sums.merge(wm_all, on=key, how="left").merge(wm_bud, on=key, how="left")
    out["Частка бюджетних, %"] = np.where(out["Усього заяв"] > 0, out["Заяв на бюджет"] / out["Усього заяв"] * 100.0, np.nan)
    return out

def code_agg(df: pd.DataFrame) -> pd.DataFrame:
    key = ["КОД", "ГАЛУЗЬ"]
    sums = df.groupby(key, as_index=False).agg({"Усього заяв": "sum", "Заяв на бюджет": "sum"})
    wm_all = _wm_series(df, key, "Середній конкурсний бал", "Усього заяв", "Зважений бал (усі заявки)")
    wm_bud = _wm_series(df, key, "Середній конкурсний бал", "Заяв на бюджет", "Зважений бал (бюджет)")
    out = sums.merge(wm_all, on=key, how="left").merge(wm_bud, on=key, how="left")
    out["Частка бюджетних, %"] = np.where(out["Усього заяв"] > 0, out["Заяв на бюджет"] / out["Усього заяв"] * 100.0, np.nan)
    out["Галузь"] = out["ГАЛУЗЬ"].map(GALUZ_MAP).fillna(out["ГАЛУЗЬ"])
    out["КОД (2 цифри)"] = out["КОД"].astype(str).str[:2]
    return out

def axis_x_range_for_scores(series: pd.Series, pad_left=0.2, pad_right=0.2):
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return None
    lo = float(s.min())
    hi = float(s.max())
    left = lo - pad_left if lo >= 10 else max(0.0, lo - pad_left)
    right = hi + pad_right
    return [left, right]

def compute_sizeref(series: pd.Series, target_px: int, clip_q: float) -> float:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return 1.0
    q = np.quantile(s, clip_q)
    if q <= 0: q = s.max() if s.max() > 0 else 1.0
    # Plotly recommendation for sizemode='area'
    sizeref = 2.0 * q / (target_px ** 2)
    return float(max(sizeref, 1e-9))

# -------------------------------- Сайдбар
st.sidebar.header("Налаштування даних")
default_path = "data.csv"
csv_path = st.sidebar.text_input("Шлях до CSV у репозиторії", value=default_path)
df = load_data(csv_path)

years = sorted(df["Рік"].dropna().unique().tolist())
levels = sorted(df["Освітній рівень"].dropna().unique().tolist())
st.caption(f"Дані: {len(df):,} рядків • Рік(и): {', '.join(map(str, years))} • Освітній рівень: {', '.join(levels)}")

st.sidebar.subheader("Фільтри")
gal_list = sorted(df["Галузь"].dropna().unique())
galuz_names = st.sidebar.multiselect("Галузь (назва)", options=gal_list, default=gal_list)
df_f = df[df["Галузь"].isin(galuz_names)]

codes_all = sorted(df_f["КОД"].dropna().unique())
codes = st.sidebar.multiselect("КОД", options=codes_all, default=codes_all)

spec_all = sorted(df_f[df_f["КОД"].isin(codes)]["СПЕЦІАЛЬНІСТЬ"].dropna().unique())
specs = st.sidebar.multiselect("СПЕЦІАЛЬНІСТЬ", options=spec_all, default=spec_all)

obl_all = sorted(df_f["Область"].dropna().unique())
oblasti = st.sidebar.multiselect("Область", options=obl_all, default=obl_all)

reg_all = sorted(df_f["Регіон"].dropna().unique())
regions = st.sidebar.multiselect("Регіон (макро)", options=reg_all, default=reg_all)

df_f = df_f[
    df_f["КОД"].isin(codes)
    & df_f["СПЕЦІАЛЬНІСТЬ"].isin(specs)
    & df_f["Область"].isin(oblasti)
    & df_f["Регіон"].isin(regions)
]

st.sidebar.markdown("---")
score_min = float(np.nanmin(df_f["Середній конкурсний бал"])) if not df_f.empty else 120.0
score_max = float(np.nanmax(df_f["Середній конкурсний бал"])) if not df_f.empty else 200.0
score_low, score_high = st.sidebar.slider(
    "Діапазон середнього балу (фільтр)",
    min_value=float(max(0.0, np.floor(score_min) - 1)),
    max_value=float(np.ceil(score_max) + 1),
    value=(float(np.floor(score_min)), float(np.ceil(score_max))),
    step=0.1,
)
df_f = df_f[df_f["Середній конкурсний бал"].between(score_low, score_high)]

st.sidebar.markdown("---")
by_oblast_mode = st.sidebar.checkbox("Розріз «Спеціальність × Область»", value=False)

# Колір, форма, розмір
if by_oblast_mode:
    color_choice = st.sidebar.selectbox("Колір вузлів", ["Галузь", "КОД", "Регіон"], index=0)
else:
    color_choice = st.sidebar.selectbox("Колір вузлів", ["Галузь", "КОД"], index=0)

symbol_choice = st.sidebar.selectbox("Форма позначок", ["Немає", "Регіон", "КОД (2 цифри)", "Галузь"], index=1 if by_oblast_mode else 0)
size_metric = st.sidebar.radio("Розмір бульбашок за", ["Заяв на бюджет", "Усього заяв"], index=0, horizontal=True)
size_max = st.sidebar.slider("Макс. розмір бульбашки (px)", min_value=20, max_value=80, value=44, step=2)
size_clip_q = st.sidebar.slider("Обрізати розміри за квантилем", min_value=0.80, max_value=0.99, value=0.95, step=0.01)
opacity = st.sidebar.slider("Прозорість маркерів", min_value=0.3, max_value=1.0, value=0.85, step=0.05)
use_webgl = st.sidebar.checkbox("WebGL рендеринг (швидше для великих вибірок)", value=False)
short_tooltips = st.sidebar.checkbox("Короткі підказки (рекомендовано)", value=True)

st.sidebar.markdown("---")
st.sidebar.download_button(
    "Завантажити відфільтровані рядки (CSV)",
    df_f.to_csv(index=False).encode("utf-8"),
    file_name="filtered_rows.csv",
    mime="text/csv",
)

# -------------------------------- Агрегації
spec_agg = specialty_agg(df_f)
spec_obl_agg = specialty_by_oblast(df_f)
obl_agg = oblast_agg(df_f)
code_agg_df = code_agg(df_f)

# -------------------------------- KPI
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Рядків (після фільтрів)", f"{len(df_f):,}")
c2.metric("Спеціальностей", f"{spec_agg['СПЕЦІАЛЬНІСТЬ'].nunique():,}")
c3.metric("Областей", f"{obl_agg['Область'].nunique():,}")
c4.metric("Кодів", f"{code_agg_df['КОД'].nunique():,}")
c5.metric("Сер. геоконцентрація (HHI)", f"{spec_agg['ГеоHHI (0-1)'].mean():.2f}" if not spec_agg.empty else "—")

# -------------------------------- Побудова скатера
def make_scatter(
    df_plot: pd.DataFrame,
    xcol: str,
    ycol: str,
    color_col: str,
    title: str,
    symbol_col: str | None = None,
):
    if df_plot.empty:
        st.info("Немає даних для відображення з обраними фільтрами.")
        return

    df_plot = df_plot.copy()
    df_plot["КОД (2 цифри)"] = df_plot["КОД"].astype(str).str[:2]

    # Розмір та sizeref (акуратні бульбашки)
    size_series = df_plot[size_metric]
    sizeref = compute_sizeref(size_series, target_px=size_max, clip_q=size_clip_q)

    # Які поля показати у підказці
    by_oblast = "Область" in df_plot.columns
    cd = ["СПЕЦІАЛЬНІСТЬ", "КОД", "Усього заяв", "Заяв на бюджет", "Частка бюджетних, %"]
    if by_oblast:
        cd += ["Область", "Регіон"]
    if "ТОП області (частка заяв)" in df_plot.columns:
        cd += ["ТОП області (частка заяв)"]

    scatter_kwargs = dict(
        data_frame=df_plot,
        x=xcol,
        y=ycol,
        color=color_col if color_col in df_plot.columns else None,
        size=size_metric,
        size_max=size_max,
        hover_name="СПЕЦІАЛЬНІСТЬ",
        custom_data=cd,
        render_mode="webgl" if use_webgl else "auto",
        labels={xcol: xcol, ycol: ycol},
        opacity=opacity,
    )
    if symbol_col and symbol_col in df_plot.columns and symbol_choice != "Немає":
        scatter_kwargs["symbol"] = symbol_col

    fig = px.scatter(**scatter_kwargs)

    # Акуратні маркери й осі
    xr = axis_x_range_for_scores(df_plot[xcol], pad_left=0.2, pad_right=0.2)
    if xr:
        fig.update_xaxes(range=xr, showgrid=True, gridcolor="rgba(0,0,0,0.06)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(0,0,0,0.06)", tickformat=",")

    fig.update_traces(
        marker=dict(
            sizemode="area",
            sizeref=sizeref,
            sizemin=6,
            line=dict(width=0.7, color="rgba(0,0,0,0.25)"),
        ),
        selector=dict(mode="markers"),
    )

    # Короткі підказки
    if short_tooltips:
        # побудуємо індекси customdata
        idx = {c: i for i, c in enumerate(cd)}
        ln = []
        ln.append(f"<b>%{{customdata[{idx['СПЕЦІАЛЬНІСТЬ']}]}}</b> · КОД %{{customdata[{idx['КОД']}]}}")
        if by_oblast:
            ln.append(f"Область: %{{customdata[{idx['Область']}]}} · %{{customdata[{idx['Регіон']}]}}")
        ln.append("Бал: %{x:.1f} • Y: %{y:,.0f}")
        ln.append(f"Бюджетні: %{{customdata[{idx['Заяв на бюджет']}]:,.0f}} "
                  f"(%{{customdata[{idx['Частка бюджетних, %']}:.0f}}%)")
        if "ТОП області (частка заяв)" in idx:
            ln.append(f"Топ області: %{{customdata[{idx['ТОП області (частка заяв)']}]}}")
        hovertemplate = "<br>".join(ln) + "<extra></extra>"
        fig.update_traces(hovertemplate=hovertemplate)

    fig.update_layout(
        title=dict(
            text=title,
            y=0.98,              # трохи нижче верху фігури
            x=0.01,
            xanchor="left",
            yanchor="top",
        ),
        margin=dict(l=10, r=10, t=90, b=80),  # більше top і місце знизу під легенду
        # Легенду переносимо під графік (y<0) горизонтально
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.20,             # ПОЗА областю побудови, під осями
            x=0.0,
            xanchor="left",
            bgcolor="rgba(255,255,255,0.6)"
        ),
        hovermode="closest",
    )

    st.plotly_chart(fig, use_container_width=True)

# -------------------------------- Скатери по спеціальностях
st.markdown("### Спеціальності — скатер графіки")

symbol_col_map = {
    "Немає": None,
    "Регіон": "Регіон",
    "КОД (2 цифри)": "КОД (2 цифри)",
    "Галузь": "Галузь",
}
symbol_col = symbol_col_map.get(symbol_choice)

tabs = st.tabs(["Y: Усього заяв", "Y: Заяв на бюджет"])

with tabs[0]:
    if by_oblast_mode:
        make_scatter(
            spec_obl_agg,
            xcol="Зважений бал (усі заявки)",
            ycol="Усього заяв",
            color_col=color_choice,
            symbol_col=symbol_col,
            title="Спеціальність×Область: зважений бал (усі заявки) vs Усього заяв",
        )
    else:
        make_scatter(
            spec_agg,
            xcol="Зважений бал (усі заявки)",
            ycol="Усього заяв",
            color_col=color_choice,
            symbol_col=symbol_col,
            title="Спеціальність: зважений бал (усі заявки) vs Усього заяв",
        )

with tabs[1]:
    if by_oblast_mode:
        make_scatter(
            spec_obl_agg,
            xcol="Зважений бал (бюджет)",
            ycol="Заяв на бюджет",
            color_col=color_choice,
            symbol_col=symbol_col,
            title="Спеціальність×Область: зважений бал (бюджет) vs Заяв на бюджет",
        )
    else:
        make_scatter(
            spec_agg,
            xcol="Зважений бал (бюджет)",
            ycol="Заяв на бюджет",
            color_col=color_choice,
            symbol_col=symbol_col,
            title="Спеціальність: зважений бал (бюджет) vs Заяв на бюджет",
        )

st.markdown("---")

# -------------------------------- Рейтинг за «Попит×Якість»
st.markdown("### Рейтинг спеціальностей — індекс «Попит×Якість»")
if spec_agg.empty:
    st.info("Немає даних.")
else:
    top_n = st.slider("Топ N за індексом", 5, max(5, len(spec_agg)), 20, 1)
    top_df = spec_agg.sort_values("Індекс Попит×Якість (0-100)", ascending=False).head(top_n)
    fig_ix = px.bar(
        top_df,
        x="СПЕЦІАЛЬНІСТЬ",
        y="Індекс Попит×Якість (0-100)",
        color="Галузь",
        hover_data={"КОД": True, "Усього заяв": True, "Зважений бал (усі заявки)": ":.1f"},
    )
    fig_ix.update_layout(
        xaxis_title="",
        yaxis_title="Індекс (0–100)",
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    st.plotly_chart(fig_ix, use_container_width=True)

st.markdown("---")

# -------------------------------- Області
st.markdown("### Області")

t2 = st.tabs(["Топ областей за заявами", "Зважений бал по областях", "Бульбашкова область"])

with t2[0]:
    if obl_agg.empty:
        st.info("Немає даних.")
    else:
        top_n = st.slider("Топ N областей за 'Усього заяв'", 5, max(5, len(obl_agg)), 15, 1)
        top_df = obl_agg.sort_values("Усього заяв", ascending=False).head(top_n)
        fig = px.bar(top_df, x="Область", y="Усього заяв", text="Усього заяв", color="Регіон")
        fig.update_traces(textposition="outside")
        fig.update_layout(xaxis_title="", yaxis_title="Усього заяв", margin=dict(l=10, r=10, t=40, b=10),
                          legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
        st.plotly_chart(fig, use_container_width=True)

with t2[1]:
    if obl_agg.empty:
        st.info("Немає даних.")
    else:
        metric_choice = st.radio(
            "Метрика зважування балу:",
            ["Зважений бал (усі заявки)", "Зважений бал (бюджет)"],
            horizontal=True,
        )
        sorted_df = obl_agg.sort_values(metric_choice, ascending=False)
        yr = axis_x_range_for_scores(sorted_df[metric_choice], pad_left=0.2, pad_right=0.2)
        fig = px.bar(sorted_df, x="Область", y=metric_choice, color="Регіон")
        if yr:
            fig.update_yaxes(range=yr)
        fig.update_layout(xaxis_title="", yaxis_title=metric_choice, margin=dict(l=10, r=10, t=40, b=10),
                          legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
        st.plotly_chart(fig, use_container_width=True)

with t2[2]:
    if obl_agg.empty:
        st.info("Немає даних.")
    else:
        # аналогічна акуратна бульбашкова логіка
        sref = compute_sizeref(obl_agg["Заяв на бюджет"], target_px=size_max, clip_q=size_clip_q)
        fig = px.scatter(
            obl_agg,
            x="Зважений бал (усі заявки)",
            y="Заяв на бюджет",
            size=size_metric if size_metric in obl_agg.columns else "Заяв на бюджет",
            size_max=size_max,
            color="Регіон",
            hover_data={
                "Область": True,
                "Регіон": True,
                "Усього заяв": True,
                "Заяв на бюджет": True,
                "Частка бюджетних, %": ":.1f",
                "Зважений бал (усі заявки)": ":.1f",
                "Зважений бал (бюджет)": ":.1f",
            },
            render_mode="webgl" if use_webgl else "auto",
            opacity=opacity,
        )
        xr = axis_x_range_for_scores(obl_agg["Зважений бал (усі заявки)"], pad_left=0.2, pad_right=0.2)
        if xr:
            fig.update_xaxes(range=xr)
        fig.update_yaxes(tickformat=",", showgrid=True, gridcolor="rgba(0,0,0,0.06)")
        fig.update_xaxes(showgrid=True, gridcolor="rgba(0,0,0,0.06)")
        fig.update_traces(marker=dict(sizemode="area", sizeref=sref, sizemin=6,
                                      line=dict(width=0.7, color="rgba(0,0,0,0.25)")))
        fig.update_layout(
            xaxis_title="Зважений бал (усі заявки)",
            yaxis_title="Заяв на бюджет",
            margin=dict(l=10, r=10, t=40, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# -------------------------------- Коди спеціальностей
st.markdown("### Коди спеціальностей")

t3 = st.tabs(["КОД — заяви (bar)", "КОД — скатер"])

with t3[0]:
    if code_agg_df.empty:
        st.info("Немає даних.")
    else:
        fig = px.bar(
            code_agg_df.sort_values("Усього заяв", ascending=False),
            x="КОД",
            y="Усього заяв",
            color="Галузь",
            text="Усього заяв",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(xaxis_title="КОД", yaxis_title="Усього заяв", margin=dict(l=10, r=10, t=40, b=10),
                          legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
        st.plotly_chart(fig, use_container_width=True)

with t3[1]:
    if code_agg_df.empty:
        st.info("Немає даних.")
    else:
        sref = compute_sizeref(code_agg_df["Заяв на бюджет"], target_px=size_max, clip_q=size_clip_q)
        fig = px.scatter(
            code_agg_df,
            x="Зважений бал (усі заявки)",
            y="Усього заяв",
            size=size_metric if size_metric in code_agg_df.columns else "Заяв на бюджет",
            size_max=size_max,
            color="Галузь",
            hover_data={
                "КОД": True,
                "Галузь": True,
                "Усього заяв": True,
                "Заяв на бюджет": True,
                "Частка бюджетних, %": ":.1f",
                "Зважений бал (усі заявки)": ":.1f",
                "Зважений бал (бюджет)": ":.1f",
            },
            render_mode="webgl" if use_webgl else "auto",
            opacity=opacity,
        )
        xr = axis_x_range_for_scores(code_agg_df["Зважений бал (усі заявки)"], pad_left=0.2, pad_right=0.2)
        if xr:
            fig.update_xaxes(range=xr)
        fig.update_yaxes(tickformat=",", showgrid=True, gridcolor="rgba(0,0,0,0.06)")
        fig.update_xaxes(showgrid=True, gridcolor="rgba(0,0,0,0.06)")
        fig.update_traces(marker=dict(sizemode="area", sizeref=sref, sizemin=6,
                                      line=dict(width=0.7, color="rgba(0,0,0,0.25)")))
        fig.update_layout(
            xaxis_title="Зважений бал (усі заявки)",
            yaxis_title="Усього заяв",
            margin=dict(l=10, r=10, t=40, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig, use_container_width=True)

# -------------------------------- Вивантаження агрегатів
st.markdown("---")
cda, cdb, cdc = st.columns(3)
cda.download_button(
    "⬇️ Агрегат по спеціальностях (CSV)",
    specialty_agg(df_f).to_csv(index=False).encode("utf-8"),
    "specialty_agg.csv",
    "text/csv",
)
cdb.download_button(
    "⬇️ Агрегат по областях (CSV)",
    oblast_agg(df_f).to_csv(index=False).encode("utf-8"),
    "oblast_agg.csv",
    "text/csv",
)
cdc.download_button(
    "⬇️ Агрегат по кодах (CSV)",
    code_agg(df_f).to_csv(index=False).encode("utf-8"),
    "code_agg.csv",
    "text/csv",
)

st.caption(
    "Розмір бульбашок масштабується за квантилем і коректним sizeref, тому не буде «переростків». "
    "Форма позначок (symbol) можна змінювати — зручно, щоб відрізняти регіони/групи кодів. "
    "HHI показує геоконцентрацію попиту, «Попит×Якість» — збалансований індекс для швидкого ранжування."
)
