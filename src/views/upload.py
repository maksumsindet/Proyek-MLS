"""Halaman unggah file CSV dan pilih dataset contoh."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.data import DELIMITER_OPTIONS, SAMPLE_DATASETS, load_csv_bytes, load_sample_dataset
from src.ui.components import (
    nav_button,
    render_empty_state,
    render_page_header,
    render_section_header,
    show_notice,
    stretch_kwargs,
)
from src.views.options import PAGE_HOME, PAGE_SUPERVISED, PAGE_UNSUPERVISED
from src.views.upload_preview import render_dataset_overview

DELIMITER_CHOICES = ["Otomatis", *DELIMITER_OPTIONS.keys()]

def _set_active_dataset(df: pd.DataFrame, meta: dict) -> None:
    st.session_state["df"] = df
    st.session_state["data_meta"] = meta
    st.session_state["supervised_result"] = None
    st.session_state["unsupervised_result"] = None
    for stale_key in ("sup_target_col", "uns_features", "preview_rows_slider"):
        st.session_state.pop(stale_key, None)

def _loaded_message(prefix: str, meta: dict) -> str:
    return (
        f"{prefix} '{meta['filename']}' berhasil dimuat dengan "
        f"{meta['rows']:,} baris x {meta['cols']} variabel."
    )

def _format_sample_label(key: str) -> str:
    parts = key.split(" - ", 1)
    if len(parts) == 2 and ", " in parts[1]:
        return f"{parts[0]} - {parts[1].split(', ', 1)[1]}"
    return key

def _render_upload_panel() -> None:
    st.html('<div class="panel-title"><i class="bi bi-cloud-arrow-up icon-lead"></i>Unggah File CSV</div>')
    delimiter_choice = st.selectbox(
        "Pemisah kolom",
        options=DELIMITER_CHOICES,
        index=0,
        key="upload_delimiter_choice",
    )
    uploaded = st.file_uploader(
        "Pilih file dataset .csv",
        type=["csv"],
        key="csv_file_uploader",
        help="Mendukung format CSV standar dengan batas ukuran 5 MB, 5.000 baris, dan 30 kolom.",
    )
    st.caption("Format CSV standar dengan batas maksimal 5 MB, 5.000 baris, dan 30 variabel.")
    if uploaded is None:
        st.session_state["last_upload_sig"] = None
        return

    sig = (uploaded.name, uploaded.size, delimiter_choice)
    if st.session_state.get("last_upload_sig") == sig:
        return
    with st.spinner("Membaca dan memvalidasi file CSV..."):
        df_new, err, meta = load_csv_bytes(uploaded.getvalue(), uploaded.name, delimiter_choice)
    if err:
        st.session_state["last_upload_sig"] = sig
        show_notice("error", f"Validasi gagal: {err}")
    elif df_new is not None:
        st.session_state["last_upload_sig"] = sig
        _set_active_dataset(df_new, meta)
        show_notice("success", _loaded_message("Dataset", meta))

def _render_sample_panel() -> None:
    st.html('<div class="panel-title"><i class="bi bi-database icon-lead"></i>Muat Dataset Contoh</div>')
    sample_key = st.selectbox(
        "Pilih dataset contoh",
        options=list(SAMPLE_DATASETS.keys()),
        format_func=_format_sample_label,
        key="sample_dataset_select",
    )
    info = SAMPLE_DATASETS[sample_key]
    st.caption(f"{info['description']} Cocok untuk {info['recommended']}")
    if not st.button("Muat Dataset Contoh", key="load_sample_btn", type="secondary", **stretch_kwargs(st.button)):
        return

    with st.spinner("Memuat dataset contoh..."):
        df_sample, err, meta = load_sample_dataset(sample_key)
    if err:
        show_notice("error", err)
    elif df_sample is not None:
        _set_active_dataset(df_sample, meta)
        show_notice("success", _loaded_message("Dataset contoh", meta))

def render_upload_page() -> None:
    render_page_header(
        index_label="Input dan Eksplorasi Awal",
        title="Unggah dan Inspeksi Dataset",
        subtitle=(
            "Unggah dataset dalam format CSV dengan batas maksimal 5 MB, 5.000 baris, dan 30 variabel, "
            "atau muat contoh dataset untuk analisis berbasis Supervised dan Unsupervised Learning."
        ),
    )

    with st.container(key="upload_panels"):
        col_up, col_sample = st.columns(2, gap="large", border=True)
        with col_up:
            _render_upload_panel()
        with col_sample:
            _render_sample_panel()

    df: pd.DataFrame | None = st.session_state.get("df")
    if df is None:
        render_empty_state(
            title="Belum ada dataset yang dimuat",
            body=(
                "Unggah dataset pada panel sebelah kiri atau pilih salah satu contoh dataset "
                "di sebelah kanan untuk melihat pratinjau data, ringkasan variabel, dan statistik deskriptif."
            ),
            cta_label="Kembali ke Beranda",
            target_page=PAGE_HOME,
            key="upload_empty_back_btn",
        )
        return

    render_dataset_overview(df, st.session_state.get("data_meta") or {})

    render_section_header("Langkah Berikutnya")
    act1, act2 = st.columns(2)
    with act1:
        nav_button("Lanjut ke Supervised Learning", "upload_go_sup", PAGE_SUPERVISED, primary=True, stretch=True)
    with act2:
        nav_button("Lanjut ke Unsupervised Learning", "upload_go_unsup", PAGE_UNSUPERVISED, stretch=True)
