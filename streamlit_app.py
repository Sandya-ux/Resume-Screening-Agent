"""
streamlit_app.py - Web UI for the Resume Screening Agent.

Wraps the existing agent.py pipeline (TF-IDF + pluggable LLM judge) in a
simple upload-and-view web interface. No changes to agent.py or main.py
are required - this just calls screen_resumes() the same way main.py does.

Run:
    streamlit run streamlit_app.py

Requires: pip install streamlit
"""

import os
import tempfile
from pathlib import Path

import streamlit as st

from agent import (
    screen_resumes,
    OfflineProvider,
    AnthropicProvider,
    OllamaProvider,
    DEFAULT_ANTHROPIC_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_HOST,
)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def extract_pdf_text(file_bytes: bytes) -> str:
    """Extracts plain text from a PDF's bytes using pdfplumber."""
    import io
    import pdfplumber

    text_parts = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts).strip()


st.set_page_config(page_title="Resume Screening Agent", page_icon="📋", layout="wide")

st.title("📋 Resume Screening Agent")
st.caption("Upload a job description and a batch of resumes to get a ranked, scored shortlist.")

# ---------------------------------------------------------------------------
# Sidebar: provider selection
# ---------------------------------------------------------------------------

st.sidebar.header("Settings")

provider_choice = st.sidebar.selectbox(
    "LLM Judge",
    options=["offline", "api", "ollama"],
    index=0,
    help=(
        "offline: free, rule-based rationale, no setup.\n"
        "api: hosted Claude via Anthropic API (needs ANTHROPIC_API_KEY).\n"
        "ollama: local model via Ollama (needs Ollama running locally)."
    ),
)

model_override = None
ollama_host = DEFAULT_OLLAMA_HOST

if provider_choice == "api":
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    if has_key:
        st.sidebar.success("ANTHROPIC_API_KEY detected.")
    else:
        st.sidebar.warning("No ANTHROPIC_API_KEY found in environment/.env. Will fall back to offline.")
    model_override = st.sidebar.text_input("Claude model", value=DEFAULT_ANTHROPIC_MODEL)

elif provider_choice == "ollama":
    ollama_host = st.sidebar.text_input("Ollama host", value=DEFAULT_OLLAMA_HOST)
    model_override = st.sidebar.text_input("Ollama model", value=DEFAULT_OLLAMA_MODEL)
    st.sidebar.info("Requires Ollama running locally with the model pulled.")

tfidf_weight = st.sidebar.slider(
    "TF-IDF weight in final blend", min_value=0.0, max_value=1.0, value=0.4, step=0.05,
    help="Final score = tfidf_weight * TF-IDF + (1 - tfidf_weight) * judge score.",
)

# ---------------------------------------------------------------------------
# Main: inputs
# ---------------------------------------------------------------------------

col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Job Description")
    jd_file = st.file_uploader("Upload a .txt job description", type=["txt"])
    jd_text_input = st.text_area("...or paste it directly", height=200, placeholder="Paste job description here")

with col2:
    st.subheader("2. Resumes")
    resume_files = st.file_uploader(
        "Upload one or more resumes (.txt or .pdf)",
        type=["txt", "pdf"],
        accept_multiple_files=True,
    )

run_clicked = st.button("🚀 Screen Resumes", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Run pipeline
# ---------------------------------------------------------------------------

def build_provider():
    if provider_choice == "offline":
        return OfflineProvider()

    if provider_choice == "api":
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            st.warning("No ANTHROPIC_API_KEY set - using offline provider instead.")
            return OfflineProvider()
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        return AnthropicProvider(client, model=model_override or DEFAULT_ANTHROPIC_MODEL)

    if provider_choice == "ollama":
        return OllamaProvider(model=model_override or DEFAULT_OLLAMA_MODEL, host=ollama_host)

    return OfflineProvider()


def tier_color(tier: str) -> str:
    return {
        "Strong Fit": "🟢",
        "Possible Fit": "🟡",
        "Weak Fit": "🔴",
    }.get(tier, "⚪")


if run_clicked:
    jd_content = None
    if jd_file is not None:
        jd_content = jd_file.read().decode("utf-8")
    elif jd_text_input.strip():
        jd_content = jd_text_input.strip()

    if not jd_content:
        st.error("Please upload or paste a job description.")
    elif not resume_files:
        st.error("Please upload at least one resume (.txt).")
    else:
        with st.spinner(f"Screening {len(resume_files)} resume(s) with provider={provider_choice}..."):
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir)

                jd_path = tmp_path / "job_description.txt"
                jd_path.write_text(jd_content, encoding="utf-8")

                resumes_dir = tmp_path / "resumes"
                resumes_dir.mkdir()
                skipped = []
                for f in resume_files:
                    raw = f.read()
                    if f.name.lower().endswith(".pdf"):
                        try:
                            text = extract_pdf_text(raw)
                        except Exception as e:
                            skipped.append(f"{f.name} (PDF extraction failed: {e})")
                            continue
                        if not text:
                            skipped.append(f"{f.name} (no extractable text - likely a scanned/image PDF)")
                            continue
                        out_name = Path(f.name).stem + ".txt"
                        (resumes_dir / out_name).write_text(text, encoding="utf-8")
                    else:
                        (resumes_dir / f.name).write_bytes(raw)

                if skipped:
                    st.warning("Skipped file(s):\n" + "\n".join(f"- {s}" for s in skipped))

                provider = build_provider()

                try:
                    results = screen_resumes(str(jd_path), str(resumes_dir), provider=provider)
                except Exception as e:
                    st.error(f"Screening failed: {e}")
                    results = []

        if results:
            st.success(f"Screened {len(results)} candidate(s) using provider={results[0].provider}.")
            st.divider()
            st.subheader("Ranked Shortlist")

            for i, r in enumerate(results, start=1):
                with st.container(border=True):
                    top = st.columns([5, 2, 2, 2])
                    top[0].markdown(f"**#{i}  {r.name}**  \n`{r.file}`")
                    top[1].metric("Final Score", f"{r.final_score:.0f}/100")
                    top[2].markdown(f"**{tier_color(r.tier)} {r.tier}**")
                    top[3].markdown(f"TF-IDF: {r.tfidf_similarity:.0f}  \nJudge: {r.llm_fit_score:.0f}")

                    st.write(r.rationale)

                    detail_cols = st.columns(2)
                    with detail_cols[0]:
                        if r.matched_requirements:
                            st.markdown("**✅ Matched**")
                            for m in r.matched_requirements:
                                st.markdown(f"- {m}")
                    with detail_cols[1]:
                        if r.gaps:
                            st.markdown("**⚠️ Gaps**")
                            for g in r.gaps:
                                st.markdown(f"- {g}")

            # Downloadable JSON
            import json
            from dataclasses import asdict
            data = [asdict(r) for r in results]
            st.download_button(
                "⬇️ Download results as JSON",
                data=json.dumps(data, indent=2),
                file_name="results.json",
                mime="application/json",
            )
else:
    st.info("Upload a job description and resumes, then click **Screen Resumes**.")