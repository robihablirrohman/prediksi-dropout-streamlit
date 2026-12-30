import json
import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Dropout & Keberhasilan Akademik",
    page_icon="🎓",
    layout="wide"
)

MODEL_PATH = "best_model.joblib"
META_PATH = "model_metadata.json"

@st.cache_resource
def load_artifacts():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(META_PATH):
        st.error(
            "File `best_model.joblib` atau `model_metadata.json` tidak ditemukan. "
            "Jalankan notebook `predict_students_dropout_kdd.ipynb` terlebih dahulu "
            "dan pastikan kedua file berada di folder yang sama dengan `app.py`."
        )
        st.stop()
    model = joblib.load(MODEL_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, metadata

model, metadata = load_artifacts()

st.title("🎓 Prediksi Dropout & Keberhasilan Akademik Mahasiswa")
st.markdown(
    f"Aplikasi ini menggunakan model terbaik **{metadata['best_model_name']}** "
    "yang dipilih berdasarkan **Macro F1-score** dan dievaluasi dengan perhatian khusus "
    "pada **Precision/Recall kelas Dropout**."
)

with st.expander("📊 Ringkasan Evaluasi Model (dari Notebook KDD)"):
    st.dataframe(pd.DataFrame(metadata["metrics"]), use_container_width=True)

st.subheader("Masukkan Data Mahasiswa")

feature_order = metadata["feature_order"]
features_meta = metadata["features"]

# Bagi input ke 3 tab agar rapi dan mudah diisi
tab_demo, tab_acad, tab_macro = st.tabs([
    "Profil & Demografi",
    "Akademik (Semester 1 & 2)",
    "Ekonomi Makro"
])

def categorize_feature(col_name: str) -> str:
    lower = col_name.lower()
    if any(k in lower for k in ["curricular units", "admission grade", "previous qualification (grade)"]):
        return "acad"
    if any(k in lower for k in ["unemployment", "inflation", "gdp"]):
        return "macro"
    return "demo"

user_input = {}

with st.form("prediction_form"):
    tabs_map = {
        "demo": (tab_demo, []),
        "acad": (tab_acad, []),
        "macro": (tab_macro, [])
    }
    for col in feature_order:
        tabs_map[categorize_feature(col)][1].append(col)

    for key, (tab_obj, cols_list) in tabs_map.items():
        with tab_obj:
            grid = st.columns(3)
            for idx, col in enumerate(cols_list):
                meta = features_meta[col]
                container = grid[idx % 3]
                with container:
                    if meta["type"] == "categorical":
                        default_idx = meta["options"].index(meta["default"]) if meta["default"] in meta["options"] else 0
                        user_input[col] = st.selectbox(col, options=meta["options"], index=default_idx)
                    elif meta["type"] == "binary":
                        default_idx = meta["options"].index(meta["default"]) if meta["default"] in meta["options"] else 0
                        user_input[col] = st.selectbox(
                            col,
                            options=[0, 1],
                            index=default_idx,
                            format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)"
                        )
                    elif meta["type"] == "int":
                        user_input[col] = st.number_input(
                            col,
                            min_value=int(meta["min"]),
                            max_value=int(meta["max"]),
                            value=int(meta["default"]),
                            step=1
                        )
                    else:
                        user_input[col] = st.number_input(
                            col,
                            min_value=float(meta["min"]),
                            max_value=float(meta["max"]),
                            value=float(meta["default"]),
                            step=0.1,
                            format="%.2f"
                        )

    submitted = st.form_submit_button("🔍 Prediksi Status Mahasiswa", type="primary")

if submitted:
    input_df = pd.DataFrame([user_input])[feature_order]
    pred_class = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0]
    classes = list(model.classes_)

    st.divider()
    col_res, col_prob = st.columns([1, 1.4])

    with col_res:
        st.subheader("Hasil Prediksi")
        if pred_class == "Dropout":
            st.error(f"**Status Diprediksi: {pred_class}** (Berisiko Putus Kuliah)")
            st.caption("Rekomendasi: Lakukan pendampingan akademik/keuangan lebih awal.")
        elif pred_class == "Enrolled":
            st.warning(f"**Status Diprediksi: {pred_class}** (Masih Terdaftar/Aktif)")
            st.caption("Rekomendasi: Pantau progres SKS dan evaluasi semester berikutnya.")
        else:
            st.success(f"**Status Diprediksi: {pred_class}** (Berpotensi Lulus)")

    with col_prob:
        st.subheader("Probabilitas per Kelas")
        prob_df = pd.DataFrame({
            "Kelas": classes,
            "Probabilitas": [round(float(p), 4) for p in proba]
        }).sort_values("Probabilitas", ascending=False)
        st.bar_chart(prob_df.set_index("Kelas"))
        st.dataframe(prob_df, use_container_width=True, hide_index=True)
