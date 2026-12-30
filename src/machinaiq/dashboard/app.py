"""MachinaIQ dashboard: a client of the platform API.

Run the API first (``python -m machinaiq.api``), then
``streamlit run src/machinaiq/dashboard/app.py`` (API address: ``MACHINAIQ_API_URL``).

The dashboard loads no model and computes no prediction or decision: every number comes from the API.
"""

from __future__ import annotations

import streamlit as st

from machinaiq.dashboard.views import explorer, investigation, overview, predictive, quality

st.set_page_config(page_title="MachinaIQ | historical replay", layout="wide")
nav = st.navigation(
    [
        st.Page(overview.render, title="Operations Overview", url_path="overview", default=True),
        st.Page(explorer.render, title="Machine Explorer", url_path="explorer"),
        st.Page(predictive.render, title="Predictive Intelligence", url_path="predictive"),
        st.Page(investigation.render, title="Engineering Investigation", url_path="investigation"),
        st.Page(quality.render, title="Data & Model Quality", url_path="quality"),
    ]
)
nav.run()
