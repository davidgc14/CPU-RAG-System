import streamlit as st
from pathlib import Path
import os
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ["PROJECT_ROOT"] = str(PROJECT_ROOT)

for path in (str(PROJECT_ROOT), str(PROJECT_ROOT / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)


st.set_page_config(
    page_title="Privacy-First RAG — David García Curbelo",
    page_icon="🔒",
    layout="wide",
)

# ------------------------------------------------------------------
# Carga de modelos (una vez por proceso)
# ------------------------------------------------------------------
with st.spinner("Loading models — first load can take up to 30 seconds…"):
    from src.modules.generative_model import answer_question

# ------------------------------------------------------------------
# Cabecera
# ------------------------------------------------------------------
st.title("Privacy-First Retrieval-Augmented Generation")
st.caption(
    "Ask a question against a small document set. Everything runs locally "
    "on CPU — no external API calls, no data leaves the machine."
)

# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
with st.sidebar:
    st.header("About this demo")
    st.markdown(
        """
        - **Fully offline**: local LLM + local embeddings.
        - **Grounded answers**: the model is constrained to retrieved context.
        - **CPU-only**: runs on free-tier hosting.
        - **Sample corpus**: a handful of documents included for demo purposes.
        """
    )
    st.markdown("---")
    show_sources = st.checkbox("Show retrieved sources", value=True)
    st.markdown("---")
    st.markdown("**Code** → [GitHub](https://github.com/davidgc14/CPU-RAG-System)")
    st.caption("Built by David García Curbelo")

# ------------------------------------------------------------------
# Formulario de pregunta
# ------------------------------------------------------------------
with st.form("ask_form", clear_on_submit=False):
    question = st.text_input(
        "Your question",
        placeholder="e.g. What is the capital of Australia?",
    )
    submitted = st.form_submit_button("Ask", type="primary")

# ------------------------------------------------------------------
# Respuesta
# ------------------------------------------------------------------
if submitted:
    if not question.strip():
        st.warning("Please type a question first.")
    else:
        with st.spinner("Retrieving context and generating answer…"):
            try:
                result = answer_question(question, return_sources=show_sources)
            except Exception as e:
                st.error(f"Something went wrong: {e}")
                st.stop()

        if isinstance(result, dict):
            st.markdown("### Answer")
            st.markdown(result["answer"])

            if show_sources and result.get("sources"):
                st.markdown("### Retrieved sources")
                for src in result["sources"]:
                    label = (
                        f"**{src['filename']}** — similarity score "
                        f"{src['distance']:.3f}"
                    )
                    with st.expander(label):
                        st.write(src["text"])
        else:
            st.markdown("### Answer")
            st.markdown(result)

# ------------------------------------------------------------------
# Footer
# ------------------------------------------------------------------
st.markdown("---")
st.caption(
    "This is a reduced demo with a small model. The full pipeline supports "
    "larger models and larger corpora."
)