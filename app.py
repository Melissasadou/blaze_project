import streamlit as st
import numpy as np
import pandas as pd

# =========================
# CONFIG & STYLE
# =========================

st.set_page_config(page_title="BLAZE – Détection Thermique des Tumeurs", layout="wide")

PRIMARY_COLOR = "#0A6CF5"   # Bleu principal
SECTION_COLOR = "#0A6CF5"   # Bleu section
TEXT_COLOR = "white"

st.markdown("""
<style>
.title {
    font-size: 32px;
    font-weight: bold;
    color: #0A6CF5;
    text-align: center;
    margin-bottom: 12px;
}
.section {
    padding: 16px;
    background-color: #0A6CF5;
    border-radius: 12px;
    margin-bottom: 12px;
    color: white;
}
.section h3 {
    color: white;
    margin-top: 0;
    margin-bottom: 12px;
}
.metric-label, .metric {
    color: white !important;
}
.result-box {
    padding: 14px;
    border-radius: 10px;
    font-weight: bold;
    color: white;
    margin-top: 10px;
}
.result-ok {
    background-color: #1f7a3a;
}
.result-alert {
    background-color: #a61b1b;
}
</style>
""", unsafe_allow_html=True)


# =========================
# HEADER
# =========================

st.markdown('<div class="title">🔥 BLAZE — Détection Thermique des Tumeurs</div>', unsafe_allow_html=True)
st.markdown("---")

# ============================================
# SECTION CAPTEUR
# ============================================

col1, col2 = st.columns([1, 2])

with col1:

    acquisition_time = 12.5
    temp_max_skin = 36.2
    temp_ambient = 24.8

    st.markdown('<div class="section"><h3>Informations capteur</h3>', unsafe_allow_html=True)

    st.metric("Durée acquisition", f"{acquisition_time} s")
    st.metric("Température max peau", f"{temp_max_skin} °C")
    st.metric("Température ambiante", f"{temp_ambient} °C")

    st.markdown('</div>', unsafe_allow_html=True)


with col2:

    st.markdown('<div class="section"><h3>Courbe thermique (simulation)</h3>', unsafe_allow_html=True)

    t = np.linspace(0, acquisition_time, 200)
    temps = 32 + 4*np.exp(-t/3) + np.random.normal(0, 0.1, len(t))
    df = pd.DataFrame({"Temps (s)": t, "Température (°C)": temps})
    st.line_chart(df.set_index("Temps (s)"))

    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")

# ============================================
# SECTION MODELS IA
# ============================================

st.markdown("### Résultats des modèles IA")
ml_col, cnn_col = st.columns(2)

# === MODELE NUMERIQUE (collègue) ===
with ml_col:

    tumour = True
    depth_mm = 5.8
    size_mm = 3.6
    conf = 0.94

    st.markdown('<div class="section"><h3>Modèle ML (numérique)</h3>', unsafe_allow_html=True)

    st.metric("Tumeur détectée", "OUI" if tumour else "NON")
    st.metric("Profondeur", f"{depth_mm:.1f} mm")
    st.metric("Taille", f"{size_mm:.1f} mm")
    st.metric("Confiance", f"{conf*100:.1f}%")

    if tumour:
        st.markdown(
            '<div class="result-box result-alert">Anomalie thermique détectée.</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<div class="result-box result-ok">Aucune anomalie détectée.</div>',
            unsafe_allow_html=True
        )


    st.markdown('</div>', unsafe_allow_html=True)


# === MODELE CNN (toi) ===
with cnn_col:

    tumour2 = False
    depth2_mm = 0
    size2_mm = 0
    conf2 = 0.3

    st.markdown('<div class="section"><h3>Modèle CNN (image)</h3>', unsafe_allow_html=True)

    st.metric("Tumeur détectée", "OUI" if tumour2 else "NON")
    st.metric("Profondeur", f"{depth2_mm:.1f} mm")
    st.metric("Taille", f"{size2_mm:.1f} mm")
    st.metric("Confiance", f"{conf2*100:.1f}%")

    if tumour2:
        st.markdown(
            '<div class="result-box result-alert">Signature tumorale détectée.</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<div class="result-box result-ok">Pas de signature tumorale.</div>',
            unsafe_allow_html=True
        )

    st.markdown('</div>', unsafe_allow_html=True)

#st.caption("Prototype UI statique — phase de test avant intégration capteur + modèles réels.")
