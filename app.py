# app.py
from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np

# =========================
# CONFIGURACIÓN
# =========================
BASE = Path(__file__).parent
CSV_PATTERN = "raiavl_venta_mensual_tr_cifra_*.csv"
ENCODING = "utf-8"

# Rutas candidatas donde podrían estar los CSV (primero tu ruta original)
_CANDIDATES = [
    BASE / "conjunto_de_datos_raiavl_mensual_venta_csv" / "conjunto_de_datos",
    BASE / "data",
    BASE,  # raíz del repo
]

def _resolve_data_dir() -> Path:
    """Devuelve la primera carpeta que exista y contenga CSV con el patrón esperado."""
    for p in _CANDIDATES:
        if p.exists() and any(p.glob(CSV_PATTERN)):
            return p
    # Fallback: busca recursivo por si los CSV quedaron en otra subcarpeta
    found = list(BASE.rglob(CSV_PATTERN))
    if found:
        return found[0].parent
    # Si no hay nada, devuelve la ruta original (para que el error sea claro)
    return _CANDIDATES[0]

DATA_DIR = _resolve_data_dir()

st.set_page_config(page_title="INEGI – Ventas de Vehículos Ligeros", layout="wide")

# =========================
# UTILIDADES
# =========================
def _std_colname(name: str) -> str:
    """Normaliza nombres a AÑO, MES, MARCA, SEGMENTO, VENTA."""
    n = str(name).strip().upper().replace("Ñ", "N")
    if n in {"ANIO", "ANO", "AÑO"}:
        return "AÑO"
    if n in {"MES", "ID_MES"}:
        return "MES"
    if n == "MARCA":
        return "MARCA"
    if n in {"SEGMENTO", "TIPO"}:
        return "SEGMENTO"
    if n in {"VENTA", "UNI_VEH", "UNIDADES", "CIFRA"}:
        return "VENTA"
    return str(name).strip()

def _to_numeric_safe(x) -> pd.Series:
    """Convierte a numérico aunque llegue DataFrame por columnas duplicadas."""
    if isinstance(x, pd.DataFrame):
        x = x.iloc[:, 0]
    x = x.astype(str)
    x = x.str.replace(".", "", regex=False)
    x = x.str.replace(",", "", regex=False)
    x = x.str.replace("None", "", regex=False).str.replace("nan", "", regex=False)
    return pd.to_numeric(x, errors="coerce")

# =========================
# CARGA DE DATOS
# =========================
@st.cache_data(show_spinner=True)
def load_all_csvs(data_dir: Path) -> pd.DataFrame:
    if not data_dir.exists():
        raise FileNotFoundError(f"No existe la carpeta de datos: {data_dir.resolve()}")
    files = sorted(data_dir.glob(CSV_PATTERN))
    if not files:
        raise FileNotFoundError(
            f"No se encontraron CSV con patrón {CSV_PATTERN} en {data_dir.resolve()}"
        )

    frames = []
    for f in files:
        # Lectura robusta con fallback de encoding
        try:
            df = pd.read_csv(f, encoding=ENCODING)
        except UnicodeDecodeError:
            try:
                df = pd.read_csv(f, encoding="utf-8-sig")
            except UnicodeDecodeError:
                df = pd.read_csv(f, encoding="latin1")

        # 1) Renombrar columnas a estándar
        df.columns = [_std_colname(c) for c in df.columns]
        # 2) Quitar duplicados de columnas
        df = df.loc[:, ~df.columns.duplicated(keep="first")]

        # 3) Solo columnas de interés
        keep = [c for c in ["AÑO", "MES", "MARCA", "SEGMENTO", "VENTA"] if c in df.columns]
        df = df[keep].copy()

        # 4) Tipos y limpieza
        if "AÑO" in df:
            df["AÑO"] = pd.to_numeric(df["AÑO"], errors="coerce").astype("Int64")
        if "MES" in df:
            df["MES"] = pd.to_numeric(df["MES"], errors="coerce").astype("Int64")
        if "VENTA" in df:
            df["VENTA"] = _to_numeric_safe(df["VENTA"]).fillna(0)

        for c in ["MARCA", "SEGMENTO"]:
            if c in df.columns:
                s = df[c]
                if isinstance(s, pd.DataFrame):
                    s = s.iloc[:, 0]
                df[c] = (
                    s.astype(str)
                     .str.strip()
                     .str.replace("None", "", regex=False)
                     .replace({"nan": ""})
                )

        frames.append(df)

    data = pd.concat(frames, ignore_index=True)

    # Asegurar columnas base
    for c in ["AÑO", "MES", "MARCA", "SEGMENTO", "VENTA"]:
        if c not in data.columns:
            if c in {"AÑO", "MES"}:
                data[c] = pd.Series(dtype="Int64")
            elif c == "VENTA":
                data[c] = 0
            else:
                data[c] = ""

    # Quitar filas sin AÑO y resetear índices
    data = data.dropna(subset=["AÑO"]).reset_index(drop=True)
    return data

# =========================
# APP
# =========================
st.title("🚗 INEGI – Ventas de Vehículos Ligeros (multi-CSV)")

# Mostrar ruta detectada de forma amigable
try:
    rel = DATA_DIR.relative_to(BASE)
    ruta_mostrada = str(rel) if str(rel) else "."
except Exception:
    ruta_mostrada = str(DATA_DIR)

st.caption(
    f"Fuente: INEGI • Carpeta detectada: `{ruta_mostrada}` • "
    "Las gráficas representan **unidades vendidas (VENTA)**."
)

try:
    df = load_all_csvs(DATA_DIR)
except Exception as e:
    st.error(f"Error al cargar datos: {e}")
    st.stop()

anio_min, anio_max = int(df["AÑO"].min()), int(df["AÑO"].max())
marcas_all = sorted([m for m in df["MARCA"].dropna().unique() if str(m).strip()])
segmentos_all = sorted([s for s in df["SEGMENTO"].dropna().unique() if str(s).strip()])
meses_all = [i for i in range(1, 13) if i in set(df["MES"].dropna().astype(int))] or list(range(1, 13))

# -------------------------
# Vista previa
# -------------------------
with st.expander("👀 Vista previa", expanded=False):
    c1, c2, c3 = st.columns([2, 2, 2])
    with c1:
        rango_tabla = st.slider("Rango de años (tabla)", anio_min, anio_max, (anio_min, anio_max), key="range_table")
    with c2:
        marcas_tabla = st.multiselect("Marcas (tabla)", marcas_all, [], key="marcas_tabla")
    with c3:
        segmentos_tabla = st.multiselect("Segmentos (tabla)", segmentos_all, [], key="segmentos_tabla")

    df_tab = df[(df["AÑO"] >= rango_tabla[0]) & (df["AÑO"] <= rango_tabla[1])].copy()
    if marcas_tabla:
        df_tab = df_tab[df_tab["MARCA"].isin(marcas_tabla)]
    if segmentos_tabla:
        df_tab = df_tab[df_tab["SEGMENTO"].isin(segmentos_tabla)]

    st.write(f"**Filas:** {len(df_tab):,} · **Columnas:** {len(df_tab.columns)}")
    st.dataframe(df_tab.head(200), use_container_width=True)

# =========================
# 1) HISTOGRAMA (nuevo)
# =========================
with st.expander("📊 Histograma", expanded=True):
    c0, c1, c2, c3, c4 = st.columns([1.1, 1.1, 1.4, 1.6, 1.2])
    with c0:
        anio_hist = st.selectbox("Año", list(range(anio_min, anio_max + 1)), index=0, key="anio_hist")
    with c1:
        mes_hist = st.selectbox("Mes", ["Todos"] + list(meses_all), index=0, key="mes_hist")
    with c2:
        nivel_hist = st.selectbox(
            "Nivel de agregación",
            ["Registro (fila)", "MARCA", "SEGMENTO", "MARCA+SEGMENTO"],
            index=0,
            key="nivel_hist",
        )
    with c3:
        marcas_hist = st.multiselect("Marcas", marcas_all, [], key="marcas_hist")
    with c4:
        segmentos_hist = st.multiselect("Segmentos", segmentos_all, [], key="segmentos_hist")

    c5, c6 = st.columns([1.2, 1.2])
    with c5:
        nbins = st.slider("Bins", min_value=5, max_value=100, value=36, step=1, key="nbins_hist")
    with c6:
        logx = st.checkbox("Escala log(X)", value=False, key="logx_hist")

    # Filtrado
    df_h = df[df["AÑO"] == anio_hist].copy()
    if mes_hist != "Todos":
        df_h = df_h[df_h["MES"] == int(mes_hist)]
    if marcas_hist:
        df_h = df_h[df_h["MARCA"].isin(marcas_hist)]
    if segmentos_hist:
        df_h = df_h[df_h["SEGMENTO"].isin(segmentos_hist)]

    if df_h.empty or (df_h["VENTA"].fillna(0) <= 0).all():
        st.info("No hay ventas (> 0) para los filtros actuales.")
    else:
        if nivel_hist == "Registro (fila)":
            data_hist = df_h[["VENTA"]].copy()
            x_title = "Unidades vendidas por registro (fila)"
        elif nivel_hist == "MARCA":
            data_hist = df_h.groupby("MARCA", as_index=False)["VENTA"].sum()
            x_title = "Unidades vendidas agregadas por MARCA"
        elif nivel_hist == "SEGMENTO":
            data_hist = df_h.groupby("SEGMENTO", as_index=False)["VENTA"].sum()
            x_title = "Unidades vendidas agregadas por SEGMENTO"
        else:  # MARCA+SEGMENTO
            data_hist = df_h.groupby(["MARCA", "SEGMENTO"], as_index=False)["VENTA"].sum()
            x_title = "Unidades vendidas agregadas por MARCA+SEGMENTO"

        fig = px.histogram(
            data_hist,
            x="VENTA",
            nbins=nbins,
            log_x=logx,
            labels={"VENTA": x_title},
            title=f"Distribución de VENTA — {anio_hist}" + ("" if mes_hist == "Todos" else f" / Mes {mes_hist}"),
        )
        fig.update_layout(
            xaxis_title=x_title,
            yaxis_title="Frecuencia",
            bargap=0.08,
            margin=dict(l=40, r=10, t=35, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# =========================
# 2) DISPERSIÓN (temporal)
# =========================
with st.expander("🟣 Dispersión temporal (AÑO vs VENTA)", expanded=True):
    c0, c1, c2, c3 = st.columns([1.6, 1.3, 1.3, 1.8])

    with c0:
        rango_disp = st.slider("Rango de años", anio_min, anio_max, value=(anio_min, anio_max), key="range_disp")
    with c1:
        marcas_disp = st.multiselect("Marcas", marcas_all, [], key="marcas_disp")
    with c2:
        segmentos_disp = st.multiselect("Segmentos", segmentos_all, [], key="seg_disp")
    with c3:
        nivel = st.selectbox("Agregación", ["MARCA", "SEGMENTO"], index=0, key="nivel_disp")

    add_trend = st.checkbox("Añadir línea de tendencia", value=True, key="trend_disp")
    add_jitter = st.checkbox("Separar puntos (jitter)", value=True, key="jitter_disp")

    df_disp = df[(df["AÑO"] >= rango_disp[0]) & (df["AÑO"] <= rango_disp[1])].copy()
    if marcas_disp:
        df_disp = df_disp[df_disp["MARCA"].isin(marcas_disp)]
    if segmentos_disp:
        df_disp = df_disp[df_disp["SEGMENTO"].isin(segmentos_disp)]

    if df_disp.empty:
        st.info("No hay datos para el conjunto de filtros actual.")
    else:
        g = (
            df_disp.groupby(["AÑO", nivel], as_index=False)["VENTA"]
            .sum()
            .sort_values(["AÑO", "VENTA"], ascending=[True, False])
        )
        if g["VENTA"].fillna(0).sum() <= 0:
            st.info("No hay ventas (> 0) en el periodo / filtros seleccionados.")
        else:
            fig = px.scatter(
                g, x="AÑO", y="VENTA", color=nivel,
                hover_data=["AÑO", nivel, "VENTA"], opacity=0.9
            )
            if add_trend:
                try:
                    fig_trend = px.scatter(g, x="AÑO", y="VENTA", color=nivel, trendline="lowess")
                    for tr in fig_trend.data:
                        if "trendline" in tr.name:
                            fig.add_trace(tr)
                except Exception:
                    pass

            if add_jitter:
                jitter = (np.random.rand(len(g)) - 0.5) * 0.2
                # mover solo la 1a traza para descomprimir
                if fig.data:
                    fig.data[0].x = g["AÑO"] + jitter

            fig.update_layout(
                xaxis_title="AÑO",
                yaxis_title="Unidades vendidas (VENTA)",
                legend_title=nivel.title(),
                margin=dict(l=40, r=10, t=30, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# =========================
# 3) TOP-N MARCAS (corregido keys)
# =========================
with st.expander("🏆 Top-N marcas por ventas", expanded=True):
    c1, c2, c3, c4 = st.columns([1.1, 1.1, 1.6, 1.2])

    with c1:
        anio_sel = st.selectbox("Año", list(range(anio_min, anio_max + 1)), index=0, key="anio_top")
    with c2:
        mes_sel = st.selectbox("Mes", options=["Todos"] + list(meses_all), index=0, key="mes_top")
    with c3:
        segmentos_top = st.multiselect("Segmentos", segmentos_all, [], key="seg_top")
    with c4:
        marcas_top_filter = st.multiselect("Marcas", marcas_all, [], key="marcas_top")

    n_top = st.slider("Mostrar Top-N", 5, 30, 10, key="n_top")

    df_top = df[df["AÑO"] == anio_sel].copy()
    if mes_sel != "Todos":
        df_top = df_top[df_top["MES"] == int(mes_sel)]
    if segmentos_top:
        df_top = df_top[df_top["SEGMENTO"].isin(segmentos_top)]
    if marcas_top_filter:
        df_top = df_top[df_top["MARCA"].isin(marcas_top_filter)]

    if df_top.empty:
        st.info("No hay datos para el conjunto de filtros actual.")
    else:
        tt = (
            df_top.groupby("MARCA", as_index=False)["VENTA"]
            .sum()
            .sort_values("VENTA", ascending=False)
            .head(n_top)
        )
        if tt.empty or (tt["VENTA"].fillna(0) <= 0).all():
            st.info("No hay ventas (> 0) para los filtros actuales.")
        else:
            # Barra horizontal, líder en rojo
            tt = tt[::-1]  # para que el mayor arriba al invertir eje
            lider = tt.iloc[-1]
            tt["color"] = np.where(tt["MARCA"].eq(lider["MARCA"]), "Líder", "Resto")

            fig = px.bar(
                tt, x="VENTA", y="MARCA", orientation="h",
                text="VENTA", color="color",
                color_discrete_map={"Líder": "#E74C3C", "Resto": "#3498DB"},
                labels={"VENTA": "Unidades vendidas (VENTA)", "MARCA": "Marca"},
            )
            fig.update_traces(texttemplate="%{text:,}", textposition="outside")
            fig.update_layout(
                yaxis=dict(autorange="reversed"),
                legend_title="",
                margin=dict(l=80, r=20, t=30, b=30),
            )
            titulo = f"Top-{n_top} marcas – {anio_sel}" + ("" if mes_sel == "Todos" else f" / Mes {mes_sel}")
            st.subheader(titulo)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown(f"🥇 **Líder: {lider['MARCA']}** con **{int(lider['VENTA']):,}** unidades vendidas.")

# =========================
# PIE
# =========================
st.caption("Hecho con Streamlit • Pandas • Plotly — Datos INEGI (CSV locales)")


