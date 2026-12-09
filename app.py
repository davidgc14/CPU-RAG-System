import streamlit as st
from pathlib import Path
import os
import sys

import src.config.env_config

st.set_page_config(
    page_title="Privacy-First RAG",
    page_icon="🔒",
    layout="centered",
)

st.markdown(
    """
    <style>
      #MainMenu { visibility: hidden; }
      header[data-testid="stHeader"] { visibility: hidden; }
      footer { visibility: hidden; }
      .stDeployButton { display: none; }
      [data-testid="stSidebar"] { display: none; }
      [data-testid="stSidebarCollapsedControl"] { display: none; }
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

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ["PROJECT_ROOT"] = str(PROJECT_ROOT)
for path in (str(PROJECT_ROOT), str(PROJECT_ROOT / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)

with st.spinner("Loading models — first load can take up to 30 seconds…"):
    from src.modules.generative_model import answer_question

SUGGESTIONS = [
    "What annual leave do employees get?",
    "What approvals are needed for a NZD 75,000 purchase?",
    "What are the data breach notification obligations?",
]

# ------------------------------------------------------------------
# Estado de la sesión
# ------------------------------------------------------------------
defaults = {
    "prev_pill": None,
    "last_pill": None,
    "pending_query": None,
    "reset_pills": False,
    "autosubmit": False,
    "last_submitted": None,
    "answer": None,
    "sources": None,
    "asked": None,
    "question_input": "",
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ------------------------------------------------------------------
# Cabecera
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
# Si venimos de un clic en pill, reseteamos el widget ANTES de instanciarlo
if st.session_state.reset_pills:
    st.session_state.suggestion_pills = None
    st.session_state.reset_pills = False

st.caption("Try one of these, or write your own below:")
suggestion = st.pills(
    "Suggested questions",
    SUGGESTIONS,
    selection_mode="single",
    key="suggestion_pills",
    label_visibility="collapsed",
)

# Detectar clic nuevo (no reruns con la misma pill seleccionada)
if suggestion and suggestion != st.session_state.last_pill:
    st.session_state.last_pill = suggestion
    st.session_state.pending_query = suggestion
    st.session_state.reset_pills = True
    st.rerun()
elif suggestion is None:
    st.session_state.last_pill = None

# Aplicar pending_query al text_input ANTES de instanciarlo
if st.session_state.pending_query:
    st.session_state.question_input = st.session_state.pending_query
    st.session_state.autosubmit = True
    st.session_state.pending_query = None

# ------------------------------------------------------------------
# Input manual + botón Ask (sin form para permitir inyección desde session_state)
# ------------------------------------------------------------------
col_q, col_b = st.columns([4, 1], vertical_alignment="bottom")
with col_q:
    question = st.text_input(
        "Your question",
        placeholder="e.g. Who is the Data Protection Officer?",
        label_visibility="collapsed",
        key="question_input",
    )
with col_b:
    ask = st.button("Ask", type="primary", use_container_width=True)

# ------------------------------------------------------------------
# Decidir qué procesar
# ------------------------------------------------------------------
current = (question or "").strip()
to_process = None

if st.session_state.autosubmit and current:
    to_process = current
    st.session_state.autosubmit = False
elif ask and current:
    to_process = current
elif ask and not current:
    st.warning("Please type a question first.")
elif current and current != st.session_state.last_submitted:
    # Cubre el caso de pulsar Enter sin botón (sin form, Enter provoca rerun)
    to_process = current

if to_process:
    st.session_state.last_submitted = to_process

# ------------------------------------------------------------------
# Procesar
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
    st.markdown(f"**Answer:**\t {st.session_state.answer}")

    if show_sources and st.session_state.sources:
        st.markdown("**Retrieved sources**")
        for src in st.session_state.sources:
            label = f"`{src['filename']}` — similarity {src['distance']:.3f}"
            with st.expander(label):
                st.write(src["text"])