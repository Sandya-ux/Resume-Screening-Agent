# Resume Screening Agent

An AI agent that takes a job description and a batch of resumes, and returns a ranked shortlist with a fit score and a short, specific rationale for every candidate.

One sentence: this agent takes a job description + a set of resumes and produces a ranked shortlist, each with a 0-100 fit score, a tier (Strong/Possible/Weak Fit), and a rationale explaining why.

Built for the Rooman Technologies 24-Hour AI Agent Challenge (Resume Screening Agent, Intermediate).

Two ways to use it: a **CLI** (`main.py`) and a **web UI** (`streamlit_app.py`) that both call the same underlying pipeline in `agent.py`.

## 1. What it does

- Loads a job description and a batch of resumes.
- Scores each resume against the job description with TF-IDF cosine similarity — a classic, deterministic NLP similarity method that needs no API key, no GPU, and no external service.
- Sends the job description + each resume to an LLM judge, which acts as a recruiter layer: it reads for context, synonyms, and seniority that TF-IDF can't detect, and returns a fit score + rationale + matched requirements + gaps as structured JSON.
- Blends the two scores (weighted average, TF-IDF anchoring the LLM) into a final score, sorts candidates, and prints/saves/displays the ranked shortlist.
- The web UI additionally accepts resumes as **PDF** uploads (extracted to text via `pdfplumber`) alongside plain `.txt` files.

## 2. Three interchangeable LLM judges — pick at runtime

The LLM layer is pluggable. You choose which "judge" reasons about fit via `--provider` (CLI) or a sidebar dropdown (web UI):

| Provider | What it is | Needs | Cost |
|---|---|---|---|
| `offline` | No LLM. Rule-based rationale from keyword overlap + the TF-IDF score. | Nothing | Free |
| `api` | Hosted Claude via the Anthropic API. | `ANTHROPIC_API_KEY` | Pay-per-use |
| `ollama` | A local LLM running on your own machine via Ollama. | Ollama installed + a model pulled | Free, runs on your hardware |
| `auto` (CLI default) | Auto-detects: uses `api` if a key is set, else tries `ollama` if a local server responds, else falls back to `offline`. | — | — |

This means the agent always runs end-to-end, regardless of what's configured on the machine running it — including a machine with no API key and no Ollama at all (it just uses `offline`). Every provider also falls back to the rule-based judgement automatically if its own call fails for any reason (bad JSON, network error, model not running), so a flaky call never crashes a run.

## 3. Install

Requires Python 3.9+.

```
cd resume-screening-agent
pip install -r requirements.txt
```

Dependencies: `scikit-learn` (TF-IDF + cosine similarity), `requests` (used only by the `ollama` provider), `anthropic` (used only by the `api` provider), `python-dotenv` (optional, for loading `.env`), `streamlit` (web UI), `pdfplumber` (PDF resume text extraction in the web UI).

## 4. Configure a provider (optional — offline mode needs no setup)

To use `--provider api` (Claude, hosted):

```
cp .env.example .env
# edit .env and paste your key:
# ANTHROPIC_API_KEY=sk-ant-...
```

Get a key at https://console.anthropic.com.

To use `--provider ollama` (local, no API key, no cost):

```
# 1. Install Ollama: https://ollama.com/download
# 2. Pull a small model once:
ollama pull llama3.2
# 3. Ollama runs a local server automatically on http://localhost:11434
```

To use `--provider offline`: nothing to configure — it's the default fallback and always works.

## 5. Run it (CLI)

```
# Auto-detect the best available provider (recommended default)
python main.py --jd data/job_description.txt --resumes data/resumes

# Force a specific provider
python main.py --jd data/job_description.txt --resumes data/resumes --provider offline
python main.py --jd data/job_description.txt --resumes data/resumes --provider ollama
python main.py --jd data/job_description.txt --resumes data/resumes --provider api

# Override the model
python main.py --provider api --model claude-3-5-sonnet-20241022 ...
python main.py --provider ollama --model phi3:mini ...

# Point at a remote/non-default Ollama server
python main.py --provider ollama --ollama-host http://192.168.1.50:11434 ...

# Save as CSV instead of JSON
python main.py --jd data/job_description.txt --resumes data/resumes --out sample_output/results.csv
```

This prints a ranked shortlist to the console and saves it to `sample_output/results.json` by default.

CLI resumes must be plain `.txt` files (one resume per file).

## 6. Run it (Web UI)

```
streamlit run streamlit_app.py
```

This opens a browser tab where you can:

- Upload a job description as a `.txt` file, or paste it directly into a text box.
- Upload one or more resumes as `.txt` **or `.pdf`** files (PDFs are converted to text automatically via `pdfplumber`; scanned/image-only PDFs with no extractable text are skipped with a warning).
- Pick the LLM judge (`offline` / `api` / `ollama`) from the sidebar, with inline hints about what each needs.
- Adjust the TF-IDF weight used in the final blend with a slider (default 0.4).
- View each candidate's final score, tier, TF-IDF/judge sub-scores, rationale, matched requirements, and gaps in a card layout.
- Download the full ranked shortlist as JSON.

The web UI calls `screen_resumes()` from `agent.py` the same way `main.py` does — no separate scoring logic.

## 7. Sample data & sample runs included

- `data/job_description.txt` — a Backend Software Engineer (Python) role.
- `data/resumes/` — 7 synthetic resumes spanning a deliberate range of fit: a strong senior backend match, a solid mid-level backend match, a data engineer (adjacent skills), a junior/intern backend candidate, and three weak fits (frontend, mobile, generalist) to test that the agent correctly ranks non-matches low.
- `sample_output/results_offline.json` / `.csv` — a full run with `--provider offline`.
- `sample_output/results_api_mock.json` — the `api` provider's code path (prompt → Anthropic call → JSON parsing → blending → ranking), exercised against a mocked Claude-shaped client since this dev sandbox had no live API key. With a real `ANTHROPIC_API_KEY`, `main.py --provider api` produces the same output shape using real Claude responses.
- `sample_output/results_ollama_mock.json` — the `ollama` provider's code path, exercised end-to-end (real HTTP call) against a local mock server replicating Ollama's actual `/api/chat` contract, since this dev sandbox had no outbound internet access to install Ollama itself. With Ollama installed and a model pulled, `main.py --provider ollama` produces the same output shape using real local-model responses.

## 8. Design choices

- **Why TF-IDF + cosine similarity as the NLP method.** It's fast, fully deterministic, needs no external calls, and is a well-understood, defensible baseline for document similarity. It gives every run a reproducible "anchor" score that the LLM judge's more subjective judgement is blended against, reducing the risk of an LLM being overconfident about a resume that doesn't actually share much content with the JD.
- **Why also use an LLM on top of TF-IDF, instead of just one method.** TF-IDF only sees surface-level word/n-gram overlap: it cannot tell that "built Django REST Framework APIs" satisfies a requirement for "REST API experience," or that a "Data Engineer" may still be a strong backend fit. The LLM layer adds that contextual judgement and produces a human-readable rationale, matched requirements, and gaps — what actually makes a shortlist useful to a recruiter.
- **Why three swappable providers instead of one.** Different reviewers/users have different constraints: some want zero setup, some already pay for Claude, some don't want to use any hosted API at all. Rather than picking one and forcing everyone into it, the LLM judge is an interface (`LLMProvider.judge(...)`) with three implementations, selected at runtime via `--provider` or the sidebar. This also means the quality of the judgement is a transparent, documented tradeoff (see below) rather than a hidden default.
- **Why blend rather than just use the judge's score.** LLM judges (hosted or local) can be too generous, too harsh, or non-reproducible run to run. Blending (default 40% TF-IDF / 60% judge, adjustable in the web UI) keeps the judge's contextual reasoning as the main signal while damping outliers with a stable, checkable number.
- **Why batch-normalize the TF-IDF score.** Raw TF-IDF cosine similarity between a JD and a resume is typically low in absolute terms (see Limitations) — even an excellent match rarely tops ~25/100 because the documents share only a fraction of their vocabulary. We rescale scores within each run (min→0, max→100) so the ranking is readable, while still reporting the raw score alongside it for transparency.
- **Why PDF support only in the web UI, not the CLI.** The web UI is the more natural place for a recruiter to drag-and-drop resumes as-received (usually PDFs); the CLI stays focused on the plain-text pipeline and sample data. `pdfplumber` extraction is isolated to `streamlit_app.py` so `agent.py`'s core contract (folder of `.txt` files in) is unchanged.
- **Model/API choice.** Claude Haiku by default for `api` (cheap, fast for a short per-resume prompt); Llama 3.2 by default for `ollama` (small enough to run on a laptop CPU); both overridable via `--model` (CLI) or the sidebar text field (web UI).

## 9. Tradeoffs and limitations

- **Provider quality is not interchangeable in practice.** A hosted model (Claude, or a large model via a free API like Groq) reasons more reliably and follows the strict JSON schema more consistently than a small local model (~1-3B parameters) run via Ollama on CPU. Small local models are more likely to produce malformed JSON (caught by the fallback) or shallower reasoning that's closer to keyword matching than genuine judgement. This is a real, documented tradeoff of choosing `ollama` for zero-cost/no-API-key operation — a larger local model (7-8B) narrows the gap but is slower on CPU-only hardware.
- **Ollama and Anthropic call paths were validated with mocks, not live services**, because this build environment had no outbound internet access to ollama.com and no API key. Both mocks replicate the real request/response contract exactly (same HTTP endpoints and JSON shapes for Ollama, same SDK call signature for Anthropic), so switching to a real key or a real local Ollama install requires no code changes — only configuration.
- **TF-IDF absolute scores are compressed and corpus-dependent.** They reflect relative similarity within a batch, not a universal "% match." Adding/removing resumes from the folder (or upload batch) changes every other resume's normalized score, since normalization is batch-relative. Documented behavior, not a bug — see `agent.py::normalize_scores`.
- **PDF extraction only handles text-based PDFs.** Scanned/image-only PDFs with no embedded text layer produce no extractable text and are skipped with a warning in the web UI; OCR is out of scope.
- **Blend weighting (40/60 default) and tier thresholds are heuristics**, not tuned against labeled ground truth. With real hiring outcome data, these should be calibrated rather than assumed.
- **Not stress-tested against adversarial/keyword-stuffed resumes.** A resume pasting the entire JD as invisible text would likely score artificially high on the TF-IDF layer; the LLM layer partially guards against this by reasoning over actual claims, but this wasn't specifically tested.

## 10. Project structure

```
resume-screening-agent/
├── agent.py              # TF-IDF similarity, LLMProvider interface + 3 implementations, blending, ranking
├── main.py                # CLI entrypoint, --provider switch
├── streamlit_app.py        # Web UI: upload JD + resumes (.txt/.pdf), pick provider, view/download shortlist
├── requirements.txt
├── .env.example
├── data/
│   ├── job_description.txt
│   └── resumes/           # 7 sample .txt resumes
└── sample_output/
    ├── results_offline.json / .csv
    ├── results_api_mock.json
    └── results_ollama_mock.json
```#   R e s u m e - S c r e e n i n g - A g e n t  
 #   R e s u m e - S c r e e n i n g - A g e n t s  
 #   R e s u m e - S c r e e n i n g - A g e n t  
 