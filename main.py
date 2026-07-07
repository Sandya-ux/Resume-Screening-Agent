"""
main.py - CLI entrypoint for the Resume Screening Agent.

Usage:
    python main.py --jd data/job_description.txt --resumes data/resumes

The LLM "judge" layer is pluggable via --provider:

    --provider offline   No LLM at all. Rule-based rationale from keyword
                         overlap + the TF-IDF score. Zero setup, zero cost.

    --provider api       Hosted Claude via the Anthropic API.
                         Requires ANTHROPIC_API_KEY in the environment/.env.

    --provider ollama    A local LLM served by Ollama on your own machine.
                         No API key, no cost, no data leaves your machine.
                         Requires Ollama installed and running, and the
                         model pulled once (e.g. `ollama pull llama3.2`).

    --provider auto      (default) Picks automatically: uses "api" if
                         ANTHROPIC_API_KEY is set, else tries "ollama" if a
                         local Ollama server responds, else falls back to
                         "offline". This means the agent always runs
                         end-to-end no matter what's configured.

Other options:
    --model     override the model name (Claude model id for --provider api,
                Ollama model tag for --provider ollama)
    --ollama-host   override the Ollama server URL (default http://localhost:11434)
    --out       where to save the ranked shortlist (.json or .csv)
"""

import argparse
import json
import csv
import os
import sys
from pathlib import Path

from agent import (
    screen_resumes, results_to_dicts,
    OfflineProvider, AnthropicProvider, OllamaProvider,
    DEFAULT_ANTHROPIC_MODEL, DEFAULT_OLLAMA_MODEL, DEFAULT_OLLAMA_HOST,
)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv is optional; env vars can be set another way


def _ollama_is_reachable(host: str, timeout: float = 1.5) -> bool:
    try:
        import requests
        r = requests.get(f"{host.rstrip('/')}/api/tags", timeout=timeout)
        return r.status_code == 200
    except Exception:
        return False


def build_provider(args):
    """Resolves --provider into a concrete LLMProvider instance."""
    choice = args.provider

    if choice == "auto":
        if os.environ.get("ANTHROPIC_API_KEY"):
            choice = "api"
        elif _ollama_is_reachable(args.ollama_host):
            choice = "ollama"
        else:
            choice = "offline"
        print(f"[info] --provider auto resolved to: {choice}")

    if choice == "offline":
        print("[info] Running with provider=offline (no LLM call, rule-based rationale).")
        return OfflineProvider()

    if choice == "api":
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            print("[warn] provider=api requested but no ANTHROPIC_API_KEY found. "
                  "Falling back to offline.")
            return OfflineProvider()
        try:
            import anthropic
        except ImportError:
            print("[warn] 'anthropic' package not installed. Falling back to offline.")
            return OfflineProvider()
        client = anthropic.Anthropic(api_key=api_key)
        model = args.model or DEFAULT_ANTHROPIC_MODEL
        print(f"[info] Running with provider=api (Anthropic, model={model}).")
        return AnthropicProvider(client, model=model)

    if choice == "ollama":
        if not _ollama_is_reachable(args.ollama_host):
            print(f"[warn] provider=ollama requested but no Ollama server responded at "
                  f"{args.ollama_host}. Falling back to offline. "
                  f"(Install Ollama and run `ollama pull {args.model or DEFAULT_OLLAMA_MODEL}` "
                  f"to use this mode - see README.)")
            return OfflineProvider()
        model = args.model or DEFAULT_OLLAMA_MODEL
        print(f"[info] Running with provider=ollama (model={model}, host={args.ollama_host}).")
        return OllamaProvider(model=model, host=args.ollama_host)

    raise ValueError(f"Unknown provider: {choice}")


def print_shortlist(results):
    print("\n" + "=" * 78)
    print("RANKED SHORTLIST")
    print("=" * 78)
    for i, r in enumerate(results, start=1):
        print(f"\n#{i}  {r.name}  (file: {r.file})")
        print(f"    Final score: {r.final_score}/100   Tier: {r.tier}   "
              f"Provider: {r.provider}")
        print(f"    TF-IDF similarity (batch-normalized): {r.tfidf_similarity}/100   "
              f"(raw cosine x100: {r.tfidf_similarity_raw})")
        print(f"    Judge fit score: {r.llm_fit_score}/100")
        print(f"    Rationale: {r.rationale}")
        if r.matched_requirements:
            print(f"    Matched: {', '.join(map(str, r.matched_requirements))}")
        if r.gaps:
            print(f"    Gaps: {', '.join(map(str, r.gaps))}")
    print("\n" + "=" * 78 + "\n")


def save_results(results, out_path: str):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = results_to_dicts(results)

    if out_path.suffix.lower() == ".csv":
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            writer.writeheader()
            for row in data:
                row = dict(row)
                row["matched_requirements"] = "; ".join(map(str, row["matched_requirements"]))
                row["gaps"] = "; ".join(map(str, row["gaps"]))
                writer.writerow(row)
    else:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    print(f"Saved ranked shortlist to: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Resume Screening Agent")
    parser.add_argument("--jd", default="data/job_description.txt",
                         help="Path to the job description text file")
    parser.add_argument("--resumes", default="data/resumes",
                         help="Path to a folder of .txt resumes")
    parser.add_argument("--out", default="sample_output/results.json",
                         help="Where to save the ranked shortlist (.json or .csv)")
    parser.add_argument("--provider", choices=["auto", "offline", "api", "ollama"],
                         default="auto",
                         help="Which LLM judge to use (default: auto-detect)")
    parser.add_argument("--model", default=None,
                         help="Override the model name (Claude model id for --provider api, "
                              "Ollama model tag for --provider ollama)")
    parser.add_argument("--ollama-host", default=DEFAULT_OLLAMA_HOST,
                         help=f"Ollama server URL (default: {DEFAULT_OLLAMA_HOST})")
    args = parser.parse_args()

    if not Path(args.jd).exists():
        sys.exit(f"Job description not found: {args.jd}")
    if not Path(args.resumes).exists():
        sys.exit(f"Resumes folder not found: {args.resumes}")

    provider = build_provider(args)
    results = screen_resumes(args.jd, args.resumes, provider=provider)

    print_shortlist(results)
    save_results(results, args.out)


if __name__ == "__main__":
    main()

