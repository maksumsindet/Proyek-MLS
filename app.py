"""File utama untuk menjalankan aplikasi Streamlit StatML Studio."""

from __future__ import annotations

import html

import streamlit as st

from src.ui.components import (
    inject_styles,
    load_uny_logo_data_uri,
    navigate_to,
    render_topbar,
    stretch_kwargs,
)
from src.views import (
    PAGES,
    render_home_page,
    render_results_page,
    render_supervised_page,
    render_unsupervised_page,
    render_upload_page,
)

from src.views.options import (
    PAGE_HOME,
    PAGE_RESULTS,
    PAGE_SUPERVISED,
    PAGE_UNSUPERVISED,
    PAGE_UPLOAD,
)

PAGE_RENDERERS = {
    PAGE_HOME: render_home_page,
    PAGE_UPLOAD: render_upload_page,
    PAGE_SUPERVISED: render_supervised_page,
    PAGE_UNSUPERVISED: render_unsupervised_page,
    PAGE_RESULTS: render_results_page,
}

st.set_page_config(
    page_title="StatML Studio - Pembelajaran Mesin Statistika UNY",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_styles()

for key, default in (
    ("page", PAGE_HOME),
    ("pending_page", None),
    ("df", None),
    ("data_meta", None),
    ("supervised_result", None),
    ("unsupervised_result", None),
    ("experiment_history", []),
):
    if key not in st.session_state:
        st.session_state[key] = default

if st.session_state["pending_page"] in PAGES:
    st.session_state["page"] = st.session_state["pending_page"]
    st.session_state["pending_page"] = None

if st.session_state["page"] not in PAGE_RENDERERS:
    st.session_state["page"] = PAGE_HOME

with st.sidebar:
    logo_uri = load_uny_logo_data_uri()
    logo_html = (
        f'<img class="sidebar-brand-logo" src="{logo_uri}" alt="Logo UNY" />'
        if logo_uri
        else '<span class="metric-icon"><i class="bi bi-mortarboard-fill"></i></span>'
    )
    st.html(
        f"""
        <div class="sidebar-brand">
            {logo_html}
            <div>
                <div class="sidebar-brand-title">StatML Studio</div>
                <div class="sidebar-brand-meta">Platform Pembelajaran Mesin UNY</div>
            </div>
        </div>
        """
    )

    selected_page = st.session_state["page"]
    for idx, page_name in enumerate(PAGES):
        st.button(
            page_name,
            key=f"sidebar_nav_{idx}",
            type="primary" if page_name == selected_page else "secondary",
            on_click=navigate_to,
            args=(page_name,),
            **stretch_kwargs(st.button),
        )

    meta = st.session_state.get("data_meta")
    sup_res = st.session_state.get("supervised_result")
    uns_res = st.session_state.get("unsupervised_result")

    ds_txt = (
        f"{meta['filename']} - {meta['rows']:,} x {meta['cols']}"
        if meta
        else "Belum ada dataset"
    )
    sup_txt = sup_res["algorithm"] if sup_res else "Belum dijalankan"
    uns_txt = uns_res["algorithm"] if uns_res else "Belum dijalankan"

    ds_cls = "sidebar-status-val is-active" if meta else "sidebar-status-val"
    sup_cls = "sidebar-status-val is-active" if sup_res else "sidebar-status-val"
    uns_cls = "sidebar-status-val is-active" if uns_res else "sidebar-status-val"

    st.html(
        f"""
        <div class="sidebar-status">
            <div class="sidebar-status-title"><i class="bi bi-activity icon-lead"></i>Status Sesi</div>
            <div class="sidebar-status-item">
                <div class="sidebar-status-label"><i class="bi bi-table icon-lead"></i>Dataset</div>
                <div class="{ds_cls}">{html.escape(ds_txt)}</div>
            </div>
            <div class="sidebar-status-item">
                <div class="sidebar-status-label"><i class="bi bi-cpu icon-lead"></i>Supervised</div>
                <div class="{sup_cls}">{html.escape(sup_txt)}</div>
            </div>
            <div class="sidebar-status-item">
                <div class="sidebar-status-label"><i class="bi bi-diagram-3 icon-lead"></i>Unsupervised</div>
                <div class="{uns_cls}">{html.escape(uns_txt)}</div>
            </div>
        </div>
        """
    )

render_topbar(selected_page)
PAGE_RENDERERS[selected_page]()
