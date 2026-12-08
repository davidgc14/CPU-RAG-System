import streamlit as st
from pathlib import Path
import os
import sys

# import logging

# from src.config.log_config import setup_logging

# setup_logging()
# logger = logging.getLogger(__name__)

import src.config.env_config  # execute basic config before importing other modules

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

# ------------------------------------------------------------------
# Preguntas recomendadas (adaptadas al corpus de Fake Corporation)
# ------------------------------------------------------------------
SUGGESTIONS = [
    "What annual leave do employees get?",
    "What approvals are needed for a NZD 75,000 purchase?",
    "What are the data breach notification obligations?",
]

# Estado de la sesión
if "prev_pill" not in st.session_state:
    st.session_state.prev_pill = None
if "answer" not in st.session_state:
    st.session_state.answer = None
    st.session_state.sources = None
    st.session_state.asked = None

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
            "This is a reduced demo with a tiny model. Don't get your hopes up either.\n\n"
            "---\n\n"
            "[Source code on GitHub](https://github.com/davidgc14/CPU-RAG-System)  \n"
            "*Built by David García Curbelo*"
        )

# ------------------------------------------------------------------
# Chips con preguntas sugeridas
# ------------------------------------------------------------------
st.caption("Try one of these, or write your own below:")
suggestion = st.pills(
    "Suggested questions",
    SUGGESTIONS,
    selection_mode="single",
    key="suggestion_pills",
    label_visibility="collapsed",
)

# Detectar solo el momento del clic (no reruns posteriores con el chip aún seleccionado)
pill_clicked = suggestion and suggestion != st.session_state.prev_pill
st.session_state.prev_pill = suggestion

# ------------------------------------------------------------------
# Input manual + botón Ask (dentro de un form para que Enter envíe)
# ------------------------------------------------------------------
with st.form("ask_form", clear_on_submit=False):
    col_q, col_b = st.columns([4, 1], vertical_alignment="bottom")
    with col_q:
        question = st.text_input(
            "Your question",
            placeholder="e.g. Who is the Data Protection Officer?",
            label_visibility="collapsed",
            key="question_input",
        )
    with col_b:
        ask = st.form_submit_button(
            "Ask", type="primary", use_container_width=True
        )

# ------------------------------------------------------------------
# Decidir qué procesar
# ------------------------------------------------------------------
to_process = None
if pill_clicked:
    to_process = suggestion
if ask:
    if question.strip():
        to_process = question.strip()   # el envío manual tiene prioridad
    elif not pill_clicked:
        st.warning("Please type a question first.")

# ------------------------------------------------------------------
# Procesar + persistir resultado
# ------------------------------------------------------------------
if to_process:
    try:
        with st.spinner("Retrieving context and generating answer…"):
            result = answer_question(to_process, return_sources=True)
    except Exception as e:
        st.error(f"Something went wrong: {e}")
    else:
        if isinstance(result, dict):
            st.session_state.answer = result["answer"]
            st.session_state.sources = result.get("sources", [])
        else:
            st.session_state.answer = result
            st.session_state.sources = []
        st.session_state.asked = to_process

# ------------------------------------------------------------------
# Mostrar resultado
# ------------------------------------------------------------------
show_sources = st.checkbox("Show retrieved sources", value=True)

if st.session_state.answer:
    if st.session_state.asked:
        st.markdown(f"**Question:** {st.session_state.asked}")
    st.markdown("**Answer**")
    st.markdown(st.session_state.answer)

    if show_sources and st.session_state.sources:
        st.markdown("**Retrieved sources**")
        for src in st.session_state.sources:
            label = f"`{src['filename']}` — similarity {src['distance']:.3f}"
            with st.expander(label):
                st.write(src["text"])