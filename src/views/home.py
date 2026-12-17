"""Halaman Beranda aplikasi."""

from __future__ import annotations

import streamlit as st

from src.ui.components import nav_button, render_metric_strip, render_page_header, render_section_header
from src.views.options import PAGE_RESULTS, PAGE_SUPERVISED, PAGE_UNSUPERVISED, PAGE_UPLOAD

TEAM_MEMBERS = [
    (
        "24031030001",
        "Muhammad Dahron Mustofa Maksum",
        "Arsitektur Aplikasi, Pengembangan Pipeline Supervised dan Unsupervised, Penanganan Data Imbalanced, Implementasi UI, dan Deployment Streamlit",
    ),
    (
        "24031030002",
        "Chitra Rumaisha Ulfa",
        "Perancangan Konten Beranda dan Modul Unggah Data, Kajian Metode Louvain Clustering, Pengecekan Deployment, serta Dokumentasi README",
    ),
    (
        "24031030009",
        "Muhammad Ridlolloh",
        "Pengujian Fungsional Aplikasi, Evaluasi Kasus Data Imbalanced, Identifikasi Bug Antarmuka, serta Validasi Hasil Evaluasi Model",
    ),
    (
        "24031030028",
        "Jesica Meilia Mutiara Anjani",
        "Riset dan Perancangan Referensi Desain UI/UX, Penyesuaian Deskripsi Metode Analisis, serta Koordinasi Tim",
    ),
    (
        "24031030029",
        "Sakti Mahamboro",
        "Pengelolaan Aset Identitas UNY, Kolaborasi Pembaruan UI, Penanganan Data Imbalanced, Penyusunan Dataset Contoh, serta Pengujian",
    ),
]

SYSTEM_SPECS = [
    ("Format Input", "CSV koma atau titik koma"),
    ("Ukuran File Maksimal", "5 MB"),
    ("Observasi Maksimal", "5.000 baris"),
    ("Variabel Maksimal", "30 kolom"),
    ("Komputasi", "CPU-only, Streamlit"),
]

WORKFLOW_TEXT = (
    "Unggah dataset CSV Anda atau muat salah satu dataset contoh yang tersedia, aplikasi "
    "akan menampilkan ringkasan variabel dan missing value. Kemudian pilih metode Supervised "
    "Learning atau Unsupervised Learning beserta parameternya. Seluruh hasil evaluasi, grafik, "
    "dan tabel prediksi maupun hasil klasifikasi dan clustering dapat diunduh kembali dalam "
    "format CSV pada modul Hasil."
)

METHOD_CARDS = [
    (
        "Supervised Klasifikasi",
        "Random Forest, Decision Tree, Support Vector Machine (SVM), AdaBoost, Bagging, "
        "Gradient Boosting, dan Logistic Regression",
    ),
    (
        "Supervised Regresi",
        "Random Forest, Decision Tree, Support Vector Regression (SVR), Regresi Nonlinear, "
        "AdaBoost, Bagging, dan Gradient Boosting",
    ),
    (
        "Unsupervised Clustering",
        "Analisis Klaster Hierarki dan K-Means sebagai baseline, serta metode Advanced Clustering "
        "yakni Fuzzy C-Means (FCM), GMM (EM), DBSCAN, Graph-Based Louvain, dan Mean-Shift.",
    ),
]

def _html_table(headers: list[str], rows_html: str) -> None:
    head = "".join(f"<th>{h}</th>" for h in headers)
    st.html(
        '<div class="table-scroll-wrap"><table class="info-table">'
        f"<thead><tr>{head}</tr></thead><tbody>{rows_html}</tbody></table></div>"
    )

def _render_overview_row() -> None:
    specs_rows = "".join(f"<tr><td>{k}</td><td class='mono-val'>{v}</td></tr>" for k, v in SYSTEM_SPECS)
    st.html(
        '<div class="home-overview-grid">'
        '<div class="info-card">'
        '<h4><i class="bi bi-signpost-split icon-lead"></i>Alur Kerja Analisis</h4>'
        f"<p>{WORKFLOW_TEXT}</p>"
        "</div>"
        '<div class="table-scroll-wrap"><table class="info-table">'
        "<thead><tr><th>Ketentuan Sistem</th><th>Spesifikasi</th></tr></thead>"
        f"<tbody>{specs_rows}</tbody></table></div>"
        "</div>"
    )

def _render_quick_nav() -> None:
    render_section_header("Akses Cepat Modul", icon="bi-lightning-charge")
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        nav_button("Unggah Dataset CSV", "home_go_upload", PAGE_UPLOAD, primary=True, stretch=True)
    with c2:
        nav_button("Supervised Learning", "home_go_sup", PAGE_SUPERVISED, stretch=True)
    with c3:
        nav_button("Unsupervised Learning", "home_go_unsup", PAGE_UNSUPERVISED, stretch=True)
    with c4:
        nav_button("Hasil dan Unduh", "home_go_res", PAGE_RESULTS, stretch=True)

def render_home_page() -> None:
    render_page_header(
        index_label="Pembelajaran Mesin Statistika UNY",
        title="Selamat Datang di StatML Studio",
        subtitle=(
            "Aplikasi web interaktif untuk menjalankan analisis Supervised Learning, meliputi "
            "Klasifikasi dan Regresi, serta Unsupervised Learning, mencakup Baseline dan "
            "Advanced Clustering, berbasis CPU tanpa perlu menulis kode program secara langsung."
        ),
    )

    render_metric_strip(
        [
            ("Dataset Contoh", "6", "Bersih, Imbalanced, Skewed, Outlier", "bi-database"),
            ("Model Supervised", "14", "7 Klasifikasi dan 7 Regresi", "bi-cpu"),
            ("Metode Clustering", "7", "Baseline dan Advanced", "bi-diagram-3"),
            ("Batas Data", "5 MB", "Maks. 5.000 baris / 30 kolom", "bi-hdd"),
        ]
    )

    _render_overview_row()
    _render_quick_nav()

    render_section_header("Cakupan Metode Analisis", icon="bi-grid")
    cards_html = "".join(
        f'<div class="info-card"><h4>{title}</h4><p>{body}</p></div>'
        for title, body in METHOD_CARDS
    )
    st.html(f'<div class="card-grid-3">{cards_html}</div>')

    render_section_header("Anggota Kelompok Tim E - Program Sarjana Statistika UNY", icon="bi-people")
    rows = "".join(
        f"<tr><td class='mono-val'>{nim}</td><td>{nama}</td><td>{tugas}</td></tr>"
        for nim, nama, tugas in TEAM_MEMBERS
    )
    _html_table(["NIM", "Nama Anggota", "Pembagian Tugas"], rows)
