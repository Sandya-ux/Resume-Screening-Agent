"""
agent.py - Core logic for the Resume Screening Agent.

Pipeline:
  1. Load job description + a folder of resumes (plain text).
  2. Compute a TF-IDF cosine-similarity score for each resume against the JD.
     This is the agent's NLP similarity method: a fast, deterministic,
     fully-offline baseline that needs no API key, no GPU, and no server.
  3. Send the JD + resume + similarity score to an LLM "judge", which acts as
     a recruiter layer: it reads for context/synonyms/seniority that TF-IDF
     can't see, and returns a 0-100 fit score with a short rationale.

     THREE interchangeable LLM providers are supported (pick at runtime):
       - "offline"  : no LLM at all, rule-based rationale from keyword overlap
       - "api"      : Anthropic Claude via the hosted API (needs an API key)
       - "ollama"   : a local LLM served by Ollama on your own machine
                      (no API key, no cost, runs on your hardware)

  4. Blend the TF-IDF score and the judge's score into a final score and
     produce a ranked shortlist.

Every provider implements the same `judge(job_description, resume_text,
tfidf_score) -> dict` contract, and every provider falls back to the
rule-based judgement on any failure (bad JSON, network error, model not
running, etc.) so the pipeline never crashes mid-run.
"""

import os
import re
import json
from pathlib import Path
from dataclasses import dataclass, field, asdict

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DEFAULT_ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-3-5-haiku-20241022")
DEFAULT_OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")
DEFAULT_OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

SYSTEM_PROMPT = """You are a resume screening assistant for a hiring team.
You will be given a job description and a single candidate's resume text.

Your job:
- Judge how well this candidate fits THIS job, using only the text provided.
- Consider required qualifications more heavily than preferred ones.
- Give credit for closely related/transferable skills, but do not invent
  experience the resume does not support.
- Be concise and specific: reference actual skills/experience from the resume.

Respond with ONLY a JSON object, no markdown fences, in this exact shape:
{
  "llm_fit_score": <integer 0-100>,
  "tier": "Strong Fit" | "Possible Fit" | "Weak Fit",
  "rationale": "<2-3 sentence explanation citing specifics from the resume>",
  "matched_requirements": ["...", "..."],
  "gaps": ["...", "..."]
}
"""


@dataclass
class CandidateResult:
    name: str
    file: str
    tfidf_similarity: float
    tfidf_similarity_raw: float
    llm_fit_score: float
    final_score: float
    tier: str
    rationale: str
    matched_requirements: list = field(default_factory=list)
    gaps: list = field(default_factory=list)
    provider: str = "offline"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_job_description(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def load_resumes(resumes_dir: str) -> dict:
    """Returns {display_name: {"file":..., "text":...}} for every .txt in the folder."""
    resumes = {}
    for p in sorted(Path(resumes_dir).glob("*.txt")):
        text = p.read_text(encoding="utf-8")
        first_line = next((l.strip() for l in text.splitlines() if l.strip()), p.stem)
        resumes[first_line] = {"file": p.name, "text": text}
    return resumes


# ---------------------------------------------------------------------------
# Step 1: NLP similarity method (TF-IDF cosine similarity)
# ---------------------------------------------------------------------------

def compute_tfidf_similarities(job_description: str, resumes: dict) -> dict:
    """
    Vectorizes the JD and all resumes together with TF-IDF, then scores each
    resume by cosine similarity to the JD vector. Returns {name: 0-100 score}.
    """
    names = list(resumes.keys())
    documents = [job_description] + [resumes[n]["text"] for n in names]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),   # capture two-word skills like "unit testing"
        max_features=5000,
    )
    matrix = vectorizer.fit_transform(documents)

    jd_vector = matrix[0:1]
    resume_vectors = matrix[1:]
    sims = cosine_similarity(jd_vector, resume_vectors)[0]

    return {name: round(float(score) * 100, 2) for name, score in zip(names, sims)}


def top_overlapping_keywords(job_description: str, resume_text: str, top_n: int = 6) -> list:
    """Cheap keyword-overlap helper, used for the rule-based fallback rationale."""
    def tokenize(text):
        words = re.findall(r"[a-zA-Z][a-zA-Z\+\#\.]{1,}", text.lower())
        return set(w.strip(".") for w in words)

    stop = {
        "the", "and", "for", "with", "you", "will", "our", "are", "this",
        "your", "that", "have", "role", "team", "work", "years", "experience",
    }
    jd_words = tokenize(job_description) - stop
    resume_words = tokenize(resume_text) - stop
    overlap = sorted(jd_words & resume_words, key=len, reverse=True)
    return overlap[:top_n]


def normalize_scores(scores: dict) -> dict:
    """
    Raw TF-IDF cosine similarity scores tend to sit in a low, compressed range
    (e.g. 5-25) because a job description and a resume rarely share more than
    a fraction of their vocabulary, even for a great match. That's expected
    TF-IDF behaviour, not a bug (see README "Known limitations").

    For ranking/tiering purposes we min-max rescale scores within THIS batch
    to 0-100 so relative differences between candidates are easier to read.
    The original raw score is still reported alongside it for transparency.
    """
    values = list(scores.values())
    lo, hi = min(values), max(values)
    if hi == lo:
        return {k: 50.0 for k in scores}
    return {k: round((v - lo) / (hi - lo) * 100, 2) for k, v in scores.items()}


# ---------------------------------------------------------------------------
# Step 2: LLM judge providers (pluggable) - offline / api / ollama
# ---------------------------------------------------------------------------

def _build_user_prompt(job_description: str, resume_text: str, tfidf_score: float) -> str:
    return f"""JOB DESCRIPTION:
{job_description}

CANDIDATE RESUME:
{resume_text}

(For reference, an offline keyword-similarity score gave this resume {tfidf_score:.1f}/100.
Use your own judgement - you may agree or disagree with that number.)
"""


def _strip_fences(text: str) -> str:
    """Defensive cleanup in case a model wraps JSON in markdown fences anyway."""
    return re.sub(r"^```(json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()


def _fallback_llm_judgement(job_description: str, resume_text: str, tfidf_score: float,
                             note: str = None) -> dict:
    """Rule-based stand-in used by the offline provider, or when a live provider fails."""
    keywords = top_overlapping_keywords(job_description, resume_text)
    if tfidf_score >= 60:
        tier = "Strong Fit"
    elif tfidf_score >= 30:
        tier = "Possible Fit"
    else:
        tier = "Weak Fit"

    prefix = f"({note}; used offline fallback) " if note else "(offline fallback - no LLM call made) "
    rationale = (
        f"{prefix}Batch-normalized TF-IDF similarity to the job description is "
        f"{tfidf_score:.1f}/100. Overlapping key terms: "
        f"{', '.join(keywords) if keywords else 'few direct matches found'}."
    )
    return {
        "llm_fit_score": tfidf_score,
        "tier": tier,
        "rationale": rationale,
        "matched_requirements": keywords,
        "gaps": [],
    }


class LLMProvider:
    """Base interface every judge provider implements."""
    name = "base"

    def judge(self, job_description: str, resume_text: str, tfidf_score: float) -> dict:
        raise NotImplementedError


class OfflineProvider(LLMProvider):
    """No LLM at all - pure rule-based judgement from keyword overlap + TF-IDF score."""
    name = "offline"

    def judge(self, job_description, resume_text, tfidf_score):
        return _fallback_llm_judgement(job_description, resume_text, tfidf_score)


class AnthropicProvider(LLMProvider):
    """Hosted Claude via the Anthropic API. Needs an ANTHROPIC_API_KEY."""
    name = "api"

    def __init__(self, client, model: str = DEFAULT_ANTHROPIC_MODEL):
        self.client = client
        self.model = model

    def judge(self, job_description, resume_text, tfidf_score):
        user_prompt = _build_user_prompt(job_description, resume_text, tfidf_score)
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=500,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_prompt}],
            )
            raw_text = _strip_fences(response.content[0].text)
            return json.loads(raw_text)
        except Exception as e:
            return _fallback_llm_judgement(job_description, resume_text, tfidf_score,
                                            note=f"Anthropic API call failed: {e}")


class OllamaProvider(LLMProvider):
    """
    A local LLM served by Ollama (https://ollama.com) running on your own
    machine. No API key, no cost, no data leaves your machine. Requires:
      1. Ollama installed and running (`ollama serve`, usually automatic)
      2. The chosen model pulled once: `ollama pull llama3.2`
    """
    name = "ollama"

    def __init__(self, model: str = DEFAULT_OLLAMA_MODEL, host: str = DEFAULT_OLLAMA_HOST,
                 timeout: int = 120):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout

    def judge(self, job_description, resume_text, tfidf_score):
        import requests  # local import so the dependency is optional unless this provider is used
        user_prompt = _build_user_prompt(job_description, resume_text, tfidf_score)
        try:
            resp = requests.post(
                f"{self.host}/api/chat",
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    "stream": False,
                    "format": "json",  # ask Ollama to constrain output to valid JSON
                    "options": {"temperature": 0.2},
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            raw_text = _strip_fences(data["message"]["content"])
            return json.loads(raw_text)
        except Exception as e:
            return _fallback_llm_judgement(job_description, resume_text, tfidf_score,
                                            note=f"Ollama call failed: {e}")


# ---------------------------------------------------------------------------
# Step 3: Blend + rank
# ---------------------------------------------------------------------------

def blend_scores(tfidf_score: float, llm_score: float, tfidf_weight: float = 0.4) -> float:
    """Weighted blend: LLM judgement leads, TF-IDF anchors it and dampens hallucination."""
    return round(tfidf_weight * tfidf_score + (1 - tfidf_weight) * llm_score, 2)


def screen_resumes(job_description_path: str, resumes_dir: str,
                    provider: LLMProvider = None) -> list:
    if provider is None:
        provider = OfflineProvider()

    job_description = load_job_description(job_description_path)
    resumes = load_resumes(resumes_dir)
    if not resumes:
        raise ValueError(f"No .txt resumes found in {resumes_dir}")

    tfidf_scores_raw = compute_tfidf_similarities(job_description, resumes)
    tfidf_scores = normalize_scores(tfidf_scores_raw)

    results = []
    for name, info in resumes.items():
        tfidf_score = tfidf_scores[name]
        judgement = provider.judge(job_description, info["text"], tfidf_score)
        llm_score = float(judgement.get("llm_fit_score", tfidf_score))
        final_score = blend_scores(tfidf_score, llm_score)

        results.append(CandidateResult(
            name=name,
            file=info["file"],
            tfidf_similarity=tfidf_score,
            tfidf_similarity_raw=tfidf_scores_raw[name],
            llm_fit_score=llm_score,
            final_score=final_score,
            tier=judgement.get("tier", "Possible Fit"),
            rationale=judgement.get("rationale", ""),
            matched_requirements=judgement.get("matched_requirements", []),
            gaps=judgement.get("gaps", []),
            provider=provider.name,
        ))

    results.sort(key=lambda r: r.final_score, reverse=True)
    return results


def results_to_dicts(results: list) -> list:
    return [asdict(r) for r in results]

