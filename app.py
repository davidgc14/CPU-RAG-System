import streamlit as st
from pathlib import Path
import os
import sys

# set_page_config DEBE ser la primera llamada a Streamlit
st.set_page_config(
    page_title="Privacy-First RAG",
    page_icon="🔒",
    layout="centered",
)

# Limpieza visual: sin menú, sin header, sin footer, sin sidebar
st.markdown(
    """
    <style>
      #MainMenu { visibility: hidden; }
      header[data-testid="stHeader"] { visibility: hidden; }
      footer { visibility: hidden; }
      .stDeployButton { display: none; }
      [data-testid="stSidebar"] { display: none; }
      [data-testid="stSidebarCollapsedControl"] { display: none; }

      /* Red de seguridad para embed */
      [data-testid="stStatusWidget"] { display: none; }
      .stApp > footer { display: none; }
      .viewerBadge_container__1QSob { display: none; }
      #viewerBadge { display: none; }
      [class*="viewerBadge"] { display: none; }
      [class*="StreamlitFooter"] { display: none; }

      .block-container { padding-top: 1.5rem; padding-bottom: 1.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Rutas del proyecto
PROJECT_ROOT = Path(__file__).resolve().parent
os.environ["PROJECT_ROOT"] = str(PROJECT_ROOT)
for path in (str(PROJECT_ROOT), str(PROJECT_ROOT / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)

# Carga de modelos (una vez por proceso)
with st.spinner("Loading models — first load can take up to 30 seconds…"):
    from src.modules.generative_model import answer_question

# Estado para persistir la respuesta entre reruns
if "answer" not in st.session_state:
    st.session_state.answer = None
    st.session_state.sources = None

# ------------------------------------------------------------------
# Cabecera: título + popover de info
# ------------------------------------------------------------------
head_left, head_right = st.columns([4, 1], vertical_alignment="center")
with head_left:
    st.markdown("### Privacy-First RAG")
    st.caption("Ask a question against a small document set.")
with head_right:
    with st.popover("ℹ️ Info", use_container_width=True):
        st.markdown(
            "**Fully offline** — local LLM + local embeddings.\n\n"
            "**Grounded answers** — constrained to the retrieved context.\n\n"
            "**CPU-only** — runs on free-tier hosting.\n\n"
            "**Sample corpus** — a few documents included for demo purposes.\n\n"
            "---\n\n"
            "This is a reduced demo with a small model. The full pipeline "
            "supports larger models and corpora.\n\n"
            "---\n\n"
            "[Source code on GitHub](https://github.com/davidgc14/CPU-RAG-System)  \n"
            "*Built by David García Curbelo*"
        )

# ------------------------------------------------------------------
# Formulario
# ------------------------------------------------------------------
with st.form("ask_form", clear_on_submit=False):
    question = st.text_input(
        "Your question",
        placeholder="e.g. What is the capital of Australia?",
        label_visibility="collapsed",
    )
    submitted = st.form_submit_button("Ask", type="primary")

show_sources = st.checkbox("Show retrieved sources", value=True)

# ------------------------------------------------------------------
# Respuesta (persistida en session_state)
# ------------------------------------------------------------------
if submitted:
    if not question.strip():
        st.warning("Please type a question first.")
    else:
        with st.spinner("Retrieving context and generating answer…"):
            try:
                result = answer_question(question, return_sources=True)
            except Exception as e:
                st.error(f"Something went wrong: {e}")
                st.stop()

        if isinstance(result, dict):
            st.session_state.answer = result["answer"]
            st.session_state.sources = result.get("sources", [])
        else:
            st.session_state.answer = result
            st.session_state.sources = []

if st.session_state.answer:
    st.markdown("**Answer**")
    st.markdown(st.session_state.answer)

    if show_sources and st.session_state.sources:
        st.markdown("**Retrieved sources**")
        for src in st.session_state.sources:
            label = f"`{src['filename']}` — similarity {src['distance']:.3f}"
            with st.expander(label):
                st.write(src["text"])