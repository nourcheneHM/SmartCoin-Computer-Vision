"""SmartCoin — interface Streamlit.

Lancer depuis la RACINE du dépôt :   streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import hashlib
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from src.common.draw_utils import draw_detections  # noqa: E402
from src.common.labels import (CLASS_NAMES, SHORT_LABEL, UNKNOWN, VALUE_MILLIMES,  # noqa: E402
                               count_by_class, format_tnd, total_millimes)

st.set_page_config(page_title="SmartCoin", page_icon="🪙", layout="wide")

MODE_AI, MODE_CLASSIC, MODE_BOTH = "IA (YOLOv8)", "Classique (OpenCV)", "Comparer les deux"
DEFAULT_WEIGHTS = "models/yolov8n_aug_best.pt"

# ---------------------------------------------------------------- CSS thème SmartCoin (vert menthe)
def coin_uri(cx_label: str, fill: str, line: str) -> str:
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'>"
           f"<circle cx='32' cy='32' r='29' fill='{fill}' stroke='{line}' stroke-width='3'/>"
           f"<circle cx='32' cy='32' r='22' fill='none' stroke='{line}' stroke-width='2' stroke-dasharray='2 4'/>"
           f"<text x='32' y='39' text-anchor='middle' font-family='Arial' font-size='19' font-weight='bold' fill='{line}'>{cx_label}</text></svg>")
    return "data:image/svg+xml," + quote(svg)


LOGO = coin_uri("DT", "#F6C85F", "#8A6212")
COIN_A = coin_uri("1", "#DDF0E3", "#7FAF90")
COIN_B = coin_uri("50", "#D3EBDA", "#6FA382")
COIN_C = coin_uri("2", "#E4F4E9", "#8DBA9C")

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&display=swap');

:root { --mint-bg:#F3FBF6; --mint:#D5EFDF; --mint-line:#B4DCC3; --forest:#1F5238; --ink:#173526; --muted:#52705F; --gold:#E0A526; }

.stApp { background: var(--mint-bg); color: var(--ink); font-family: 'Nunito', sans-serif; }
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label, .stApp button, .stApp input { font-family: 'Nunito', sans-serif; }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 3.2rem; max-width: 1400px; }

/* Barre latérale */
section[data-testid="stSidebar"] { background: var(--mint); border-right: 1px solid var(--mint-line); }
section[data-testid="stSidebar"] :is(h3, p, label) { color: var(--ink); }
section[data-testid="stSidebar"] div[role="radiogroup"] { width: 100%; gap: 8px; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label {
    width: 100%; margin: 0; padding: 9px 12px; background: #F6FCF8;
    border: 1px solid var(--mint-line); border-radius: 10px; transition: background .15s;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover { background: #FFFFFF; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) { background: var(--forest); border-color: var(--forest); }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p { color: #FFFFFF; font-weight: 700; }
section[data-testid="stFileUploaderDropzone"] { background: #F6FCF8; border: 1.5px dashed #6FA382; border-radius: 12px; }

/* Bannière avec pièces */
.sc-banner {
    display: flex; align-items: center; gap: 16px; padding: 20px 26px; margin-bottom: 20px;
    border: 1px solid var(--mint-line); border-radius: 18px;
    background:
        url("__COIN_A__") right 250px top -14px / 62px no-repeat,
        url("__COIN_B__") right 150px bottom -16px / 70px no-repeat,
        url("__COIN_C__") right 60px top 10px / 48px no-repeat,
        url("__COIN_C__") right 390px bottom 10px / 30px no-repeat,
        linear-gradient(120deg, #CDEBD8, #E3F5E9);
}
.sc-logo { width: 60px; height: 60px; }
.sc-title { font-size: 32px; font-weight: 800; color: var(--forest); line-height: 1.1; }
.sc-subtitle { font-size: 14px; color: var(--muted); }

/* Cartes de résultats */
.st-key-card_ai, .st-key-card_cv {
    background: #FFFFFF; border: 1px solid var(--mint-line); border-radius: 16px;
    padding: 16px; box-shadow: 0 6px 18px rgba(31,82,56,.07);
}
.method-header { display: flex; align-items: center; flex-wrap: wrap; gap: 10px; }
.badge-ai, .badge-classic { font-weight: 800; font-size: 15px; padding: 5px 14px; border-radius: 9px; }
.badge-ai { background: var(--forest); color: #FFFFFF; }
.badge-classic { background: #F9E7B5; color: #5C4308; }
.badge-tag { font-size: 12px; color: var(--muted); background: var(--mint-bg); padding: 4px 10px; border-radius: 8px; }

.kpi-grid, .metrics-bar-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(105px, 1fr)); gap: 10px; margin-bottom: 10px; }
.kpi-box { background: var(--mint-bg); border: 1px solid #DCEFE3; border-radius: 12px; padding: 9px 10px; }
.kpi-money { display: flex; align-items: center; gap: 8px; }
.kpi-money img { width: 30px; height: 30px; }
.kpi-label { font-size: 12px; color: var(--muted); }
.kpi-value { font-size: 18px; font-weight: 800; color: var(--ink); white-space: nowrap; }
.metric-mini { padding: 6px 2px; }
.metric-mini-top { display: flex; justify-content: space-between; font-size: 12px; font-weight: 700; margin-bottom: 4px; }
.progress-track { height: 7px; background: #E3EFE7; border-radius: 99px; overflow: hidden; }
.progress-fill-green, .progress-fill-amber { height: 100%; }
.progress-fill-green { background: #2F8357; }
.progress-fill-amber { background: var(--gold); }

table.sc-table { width: 100%; border-collapse: collapse; font-size: 13px; margin-bottom: 10px; }
.sc-table th { background: var(--mint); color: var(--ink); text-align: left; padding: 6px 10px; }
.sc-table td { padding: 5px 10px; border-bottom: 1px solid #E3EFE7; }
.sc-table :is(th, td) { border-left: 0; border-right: 0; border-top: 0; }
.sc-table :is(th, td):last-child { text-align: right; }

.diff-banner-warn, .diff-banner-ok { border-radius: 12px; padding: 13px 18px; font-size: 14px; margin-top: 8px; }
.diff-banner-warn { background: #FEF5DC; border: 1px solid #EFCF7A; color: #5C4308; }
.diff-banner-ok { background: #DDF3E5; border: 1px solid #9FD3B2; color: #1B4D2B; }

.stDownloadButton button { background: #FFFFFF; color: var(--forest); border: 1px solid var(--mint-line); border-radius: 10px; font-weight: 700; }
.team-card { background: rgba(255,255,255,.6); border: 1px solid var(--mint-line); border-radius: 12px; padding: 12px 14px; font-size: 12.5px; line-height: 1.6; margin-top: 14px; }

@media (max-width: 700px) { .sc-banner { background: #D5EFDF; padding: 16px; } .sc-title { font-size: 26px; } }
</style>
"""
for key, uri in (("__COIN_A__", COIN_A), ("__COIN_B__", COIN_B), ("__COIN_C__", COIN_C)):
    CUSTOM_CSS = CUSTOM_CSS.replace(key, uri)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------- Modèles & cache
@st.cache_resource(show_spinner=False)
def get_model(weights: str):
    from src.ai.predict import load_model
    return load_model(weights)


@st.cache_data(show_spinner=False)
def run_ai_cached(img_bytes: bytes, weights: str, conf: float) -> tuple[pd.DataFrame, float]:
    from src.ai.predict import predict_image
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    model = get_model(weights)
    t0 = time.perf_counter()
    det = predict_image(model, img_bgr, conf=conf)
    return det, (time.perf_counter() - t0) * 1000


@st.cache_data(show_spinner=False)
def run_classical_cached(img_bytes: bytes) -> tuple[pd.DataFrame, float]:
    from src.evaluation.classical_runner import run_on_images
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "upload.jpg"
        path.write_bytes(img_bytes)
        det, ms = run_on_images([path])
    return det.drop(columns=["image_id"]), ms


def load_uploaded(file) -> tuple[np.ndarray, bytes]:
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    img_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        raise ValueError("Impossible d'encoder l'image importée.")
    return img_bgr, buf.tobytes()


def compute_quality_bars(det: pd.DataFrame, is_ai: bool) -> list[tuple[str, str, int, str]]:
    """Calcule 3 indicateurs synthétiques directement à partir des détections."""
    n_total = len(det)
    if n_total == 0:
        return [
            ("Confiance moy.", "0%", 0, "amber"),
            ("Taux reconnus", "0%", 0, "amber"),
            ("Score max", "0%", 0, "amber"),
        ]

    known_ratio = int(round(100 * sum(c != UNKNOWN for c in det["class_name"]) / n_total))
    scores = pd.to_numeric(det["score"], errors="coerce").dropna() if "score" in det.columns else pd.Series(dtype=float)

    if is_ai and not scores.empty:
        mean_sc = float(scores.mean())
        min_sc = float(scores.min())
        return [
            ("Confiance moy.", f"{mean_sc * 100:.0f}%", int(mean_sc * 100), "green"),
            ("Taux reconnus", f"{known_ratio}%", known_ratio, "green"),
            ("Confiance min.", f"{min_sc * 100:.0f}%", int(min_sc * 100), "green"),
        ]

    mean_sc = float(scores.mean()) if not scores.empty else 0.0
    max_sc = float(scores.max()) if not scores.empty else 0.0
    return [
        ("Score moy.", f"{mean_sc:.2f}", min(int(mean_sc * 100), 100), "amber"),
        ("Taux reconnus", f"{known_ratio}%", known_ratio, "amber"),
        ("Score max", f"{max_sc:.2f}", min(int(max_sc * 100), 100), "amber"),
    ]


def show_result(title: str, img_bgr: np.ndarray, det: pd.DataFrame, ms: float, is_ai: bool) -> None:
    badge_cls = "badge-ai" if is_ai else "badge-classic"
    tag_txt = "Modèle de Deep Learning" if is_ai else "Traitement d'image traditionnel"

    st.markdown(
        f"""
        <div class="method-header">
            <span class="{badge_cls}">{title}</span>
            <span class="badge-tag">{tag_txt}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    annotated = cv2.cvtColor(draw_detections(img_bgr, det), cv2.COLOR_BGR2RGB)
    st.image(annotated, use_container_width=True)

    names = list(det["class_name"])
    n_unknown = names.count(UNKNOWN)
    total_tnd = format_tnd(total_millimes(names))

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-box kpi-money">
                <img src="{LOGO}" alt="">
                <div>
                    <div class="kpi-label">Montant total</div>
                    <div class="kpi-value">{total_tnd}</div>
                </div>
            </div>
            <div class="kpi-box">
                <div class="kpi-label">Pièces détectées</div>
                <div class="kpi-value">{len(names)}</div>
            </div>
            <div class="kpi-box">
                <div class="kpi-label">Temps d'inférence</div>
                <div class="kpi-value">{ms:.0f} ms</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    bars = compute_quality_bars(det, is_ai=is_ai)
    bars_html = '<div class="metrics-bar-grid">'
    for label, val_str, pct, color in bars:
        fill_cls = "progress-fill-green" if color == "green" else "progress-fill-amber"
        bars_html += (
            f'<div class="metric-mini"><div class="metric-mini-top"><span>{label}</span><span>{val_str}</span></div>'
            f'<div class="progress-track"><div class="{fill_cls}" style="width:{pct}%;"></div></div></div>'
        )
    bars_html += "</div>"
    st.markdown(bars_html, unsafe_allow_html=True)

    if n_unknown:
        st.warning(f"{n_unknown} pièce(s) non reconnue(s) : exclue(s) du montant total.")

    st.markdown("**Détail des détections**")
    counts = count_by_class(names)
    rows = "".join(
        f"<tr><td>{SHORT_LABEL[c]}</td><td>{counts[c]}</td>"
        f"<td>{counts[c] * VALUE_MILLIMES[c] / 1000:.2f} TND</td></tr>"
        for c in CLASS_NAMES if counts[c] > 0
    )
    if rows:
        st.markdown(
            '<table class="sc-table"><tr><th>Valeur</th><th>Nombre</th><th>Sous-total</th></tr>'
            f"{rows}</table>",
            unsafe_allow_html=True,
        )
    else:
        st.caption("Aucune pièce reconnue.")


# ---------------------------------------------------------------- Barre latérale
with st.sidebar:
    st.markdown("### Contrôles & Paramètres")
    mode = st.radio(
        "Méthode de détection",
        [MODE_AI, MODE_CLASSIC, MODE_BOTH],
        index=2,
    )
    conf = st.slider(
        "Seuil de confiance (IA)",
        0.05,
        0.90,
        0.25,
        0.05,
        help="Plus il est élevé, moins l'IA détecte de pièces douteuses.",
    )
    found = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "models").glob("*.pt"))
    options = found or [DEFAULT_WEIGHTS]
    weights = st.selectbox(
        "Poids YOLOv8",
        options,
        index=options.index(DEFAULT_WEIGHTS) if DEFAULT_WEIGHTS in options else 0,
    )
    if mode != MODE_CLASSIC and not (ROOT / weights).exists():
        st.error(
            f"Poids introuvables : {weights}. Entraîner le modèle (voir models/README.md) "
            "ou choisir la méthode classique."
        )

    st.markdown("### Source d'image")
    src_choice = st.segmented_control(
        "Mode d'acquisition",
        ["📁 Importer", "📷 Caméra"],
        default="📁 Importer",
        label_visibility="collapsed",
    )
    if src_choice == "📷 Caméra":
        source = st.camera_input("Prendre une photo")
    else:
        source = st.file_uploader(
            "Importer une photo",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
        )

    if source is not None:
        st.image(source, caption=source.name, use_container_width=True)

    st.markdown(
        """
        <div class="team-card">
            <strong>Réalisé par :</strong><br>
            Lasisa Gherab<br>
            Adem Bahrini<br>
            Nourchene Hammami<br>
            Rayene Maaoui
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------- En-tête principal
st.markdown(
    f"""
    <div class="sc-banner">
        <img class="sc-logo" src="{LOGO}" alt="">
        <div>
            <div class="sc-title">SmartCoin</div>
            <div class="sc-subtitle">Tri et comptage des pièces tunisiennes</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("### Analyse et comparaison des pièces")
st.caption("Évaluation simultanée IA (YOLOv8) vs Classique (OpenCV)")

if source is None:
    st.info("👈 Importez une photo ou utilisez la caméra depuis le panneau gauche pour lancer l'analyse.")
    st.stop()

img, img_bytes = load_uploaded(source)
_ = hashlib.md5(img_bytes).hexdigest()  # clé stable pour le cache

use_ai = mode in (MODE_AI, MODE_BOTH)
use_classic = mode in (MODE_CLASSIC, MODE_BOTH)
results: dict[str, tuple[pd.DataFrame, float]] = {}

with st.spinner("Analyse des pièces en cours…"):
    if use_ai:
        try:
            results[MODE_AI] = run_ai_cached(img_bytes, str(ROOT / weights), conf)
        except Exception as e:  # noqa: BLE001
            st.error(f"IA indisponible : {e}")
    if use_classic:
        try:
            results[MODE_CLASSIC] = run_classical_cached(img_bytes)
        except Exception as e:  # noqa: BLE001
            st.error(f"Approche classique indisponible : {e}")

if not results:
    st.stop()

cols = st.columns(len(results), gap="large")
for col, (name, (det, ms)) in zip(cols, results.items()):
    with col.container(key="card_ai" if name == MODE_AI else "card_cv"):
        show_result(name, img, det, ms, is_ai=(name == MODE_AI))

if len(results) == 2:
    det_ai, ms_ai = results[MODE_AI]
    det_cv, ms_cv = results[MODE_CLASSIC]
    a = total_millimes(det_ai["class_name"])
    b = total_millimes(det_cv["class_name"])
    speed_diff = abs(ms_ai - ms_cv)
    faster = "OpenCV" if ms_cv < ms_ai else "YOLOv8"

    if a == b:
        st.markdown(
            f"""
            <div class="diff-banner-ok">
                ✅ <strong>Accord parfait :</strong> Les deux méthodes donnent exactement <strong>{format_tnd(a)}</strong>
                ({len(det_ai)} pièces). <strong>{faster}</strong> a été plus rapide de <strong>{speed_diff:.0f} ms</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="diff-banner-warn">
                ⚠️ <strong>Écart de montant entre les deux méthodes : {abs(a - b) / 1000:.3f} TND</strong> —
                YOLOv8 estime <strong>{format_tnd(a)}</strong> ({len(det_ai)} pièces) contre
                <strong>{format_tnd(b)}</strong> ({len(det_cv)} pièces) pour OpenCV.
                <strong>{faster}</strong> a été plus rapide de <strong>{speed_diff:.0f} ms</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------- Export & détails
export = pd.concat(
    [det.assign(methode=name) for name, (det, _ms) in results.items()], ignore_index=True
)
st.download_button(
    "⬇️ Exporter les résultats (CSV)",
    export.to_csv(index=False).encode("utf-8"),
    file_name="detections_smartcoin.csv",
    mime="text/csv",
)
with st.expander("📊 Détails complets des détections (BBox / Scores)"):
    st.dataframe(export.round(2), hide_index=True, use_container_width=True)
