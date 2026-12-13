"""
Gradio Web Application for Multilingual Healthcare Misinformation RAG
Allows users to enter health-related or general claims in English, Hindi, or Hinglish
and receive automated verification, evidence citations, and risk assessment.
"""

from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from html import escape, unescape
from pathlib import Path
import os
import re
import sys

# Prevent macOS OpenMP / Rust tokenizers thread conflict
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"

import warnings

# Suppress urllib3 and SSL warnings on macOS
warnings.filterwarnings("ignore")

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Read only this application's supported settings from the local environment file.
env_file = Path(PROJECT_ROOT) / ".env"
if env_file.is_file():
    for line in env_file.read_text(encoding="utf-8-sig").splitlines():
        name, separator, value = line.strip().partition("=")
        if separator and name.strip() in {
            "GEMINI_API_KEY", "FACT_CHECK_GEMINI_MODEL", "FACT_CHECK_LLM_BASE_URL",
            "FACT_CHECK_LLM_MODEL", "FACT_CHECK_LLM_API_KEY", "GOOGLE_FACTCHECK_API_KEY",
        }:
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            os.environ.setdefault(name.strip(), value)


def effective_gemini_key(website_key):
    return (website_key or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()


if os.getenv("RENDER"):
    os.environ.setdefault("HF_HOME", str(Path(PROJECT_ROOT) / ".cache" / "huggingface"))

import urllib.parse
import gradio as gr

try:
    from src.preprocessing import preprocess_text
    from src.language_detector import detect_language
    from src.health_classifier import health_keyword_decision, is_health_related
    from src.rag_engine import HealthcareRAGEngine, ExternalHealthcareRAGEngine
    from src.claim_analysis import answer_followup, claim_proposition, evidence_passage, match_claim_locally, match_claim_meaning, ranked_passages, synthesize_evidence, understand_claim, verify_evidence
    from src.verdict_engine import DECISIVE_CONTRADICTION_THRESHOLD, DECISIVE_SUPPORT_THRESHOLD, reconcile_gemini_review, MODERATE_SIMILARITY_THRESHOLD, assess_verdict_and_risk, generate_explanation
except ModuleNotFoundError:
    from preprocessing import preprocess_text
    from language_detector import detect_language
    from health_classifier import health_keyword_decision, is_health_related
    from rag_engine import HealthcareRAGEngine, ExternalHealthcareRAGEngine
    from claim_analysis import answer_followup, claim_proposition, evidence_passage, match_claim_locally, match_claim_meaning, ranked_passages, synthesize_evidence, understand_claim, verify_evidence
    from verdict_engine import DECISIVE_CONTRADICTION_THRESHOLD, DECISIVE_SUPPORT_THRESHOLD, reconcile_gemini_review, MODERATE_SIMILARITY_THRESHOLD, assess_verdict_and_risk, generate_explanation

# Default dataset path
DATASET_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "evidence_dataset.csv")

# Global RAG Engine instance (lazy-loaded on first use)
_rag_engine = None
_live_rag_engine = None


def get_rag_engine():
    global _rag_engine
    if _rag_engine is None:
        print("Initializing Multilingual RAG Engine...")
        _rag_engine = HealthcareRAGEngine(csv_path=DATASET_PATH)
        print("RAG Engine ready.")
    return _rag_engine


def get_live_rag_engine():
    """Creates the external-only live RAG engine without opening the local dataset."""
    global _live_rag_engine
    if _live_rag_engine is None:
        print("Initializing external-only Live RAG Engine...")
        _live_rag_engine = ExternalHealthcareRAGEngine()
    return _live_rag_engine

def result_card(claim="", verdict="", risk="", *, status="", language="",
                mode="", source=None, scores=None, ai_answer="", ai_requested=False, ai_issue="", context_method="", curated_context=""):
    if not claim.strip():
        return (
            '<section class="mv-card"><p class="mv-eyebrow">Verification result</p>'
            '<h2>Ready to verify</h2><p class="mv-note">Enter a claim or choose an '
            'example to see the verdict and supporting evidence here.</p></section>'
        )

    similarity = ""
    source_markup = ""
    if source:
        name = source.get("source", "")
        title = source.get("article_title") or source.get("claim_topic") or name
        url = source.get("url") or ""
        link = ""
        if urllib.parse.urlsplit(url).scheme in {"http", "https"}:
            link = f'<a href="{escape(url)}" target="_blank" rel="noopener noreferrer">Open source article ↗</a>'
        source_markup = (
            f'<div class="mv-source"><p class="mv-eyebrow">Featured evidence</p>'
            f'<p>{escape(str(title))}</p>{link}</div>'
        )
        if (value := source.get("similarity_score")) is not None:
            similarity = f'<span>Retrieval match {float(value):.3f}</span>'

    chart = ""
    if scores:
        indicators = []
        for label, key, color in (
            ("Support", "entailment", "#7bd5b0"),
            ("Contradiction", "contradiction", "#f29e9b"),
            ("Uncertainty", "neutral", "#e8cb82"),
        ):
            mean = sum(row[key] for row in scores.values()) / len(scores)
            value = f"{mean:.1%}"
            if key == "entailment" and mean < 0.15 and value == "15.0%":
                value = "<15%"
            indicators.append(
                f'<figure class="mv-score"><div class="mv-ring" '
                f'style="--fill:{mean:.2%};--ring-color:{color}"><strong>{escape(value)}</strong></div>'
                f'<figcaption>{label}</figcaption></figure>'
            )
        count = len(scores)
        chart = (
            f'<div class="mv-score-grid">{"".join(indicators)}</div>'
            f'<p class="mv-score-caption">Mean DeBERTa scores across {count} evaluated '
            f'{"passage" if count == 1 else "passages"}. Uncertainty represents the neutral score.</p>'
        )
    elif verdict.casefold() not in {"non-health claim", "not a medical claim"}:
        chart = '<p class="mv-note">DeBERTa percentages are unavailable for this result.</p>'

    ai_markup = ""
    if ai_answer:
        ai_markup = (
            '<section class="mv-source mv-ai"><h3>Answered by AI</h3>'
            f'<p>{escape(ai_answer)}</p></section>'
        )
    elif ai_requested:
        ai_markup = (
            '<section class="mv-source mv-ai"><h3>AI answer unavailable</h3>'
            f'<p>{escape(ai_issue or "Gemini did not return a usable answer.")}</p></section>'
        )

    verdict_tone = {
        "Supported": "supported",
        "Refuted": "refuted",
        "Uncertain / Insufficient evidence": "uncertain",
        "No relevant evidence": "uncertain",
        "Not a medical claim": "non-medical",
    }.get(verdict, "neutral")

    curated_markup = ""
    if curated_context:
        curated_markup = (
            '<section class="mv-source mv-ai"><h3>Related curated context</h3>'
            f'<p>{escape(curated_context)}</p></section>'
        )

    labels = [f"Risk: {risk}" if risk and risk != "None" else "", language,
              context_method if context_method != "Gemini" else "",
              ("Live sources" if "Live" in mode else "Curated dataset") if mode else ""]
    metadata = "".join(f"<span>{escape(label)}</span>" for label in labels if label)
    return f"""
    <section class="mv-card mv-result-row" data-verdict="{verdict_tone}">
        <div class="mv-result-claim">
            <p class="mv-eyebrow">Submitted claim</p>
            <p class="mv-claim">{escape(claim.strip())}</p>
        </div>
        <div class="mv-result-body">
            <p class="mv-eyebrow">Verification result</p>
            <h2>{escape(verdict)}</h2>
            <p class="mv-note">{escape(status)}</p>
            <div class="mv-meta">{metadata}{similarity}</div>
        </div>
        {f'<div class="mv-result-scores">{chart}</div>' if chart else ''}
        {ai_markup}
        {curated_markup}
        {source_markup}
    </section>
    """


def passage_score_summary(verdict, evidence, scores, *, reason=""):
    reason_markup = ""
    if verdict == "Uncertain / Insufficient evidence" and reason:
        reason_markup = f"<h3>Why the result is uncertain</h3><p>{escape(reason)}</p>"
    if not scores:
        return f'<section class="mv-card mv-passage-summary">{reason_markup}</section>' if reason_markup else ""

    ranked = sorted(
        scores,
        key=lambda rank: max(scores[rank]["entailment"], scores[rank]["contradiction"]),
        reverse=True,
    )
    key = {"Supported": "entailment", "Refuted": "contradiction"}.get(verdict)
    best_rank = max(ranked, key=lambda rank: scores[rank][key]) if key else ranked[0]
    row = scores[best_rank]
    if key is None:
        key = max(("entailment", "contradiction"), key=row.__getitem__)
    threshold, label = (
        (DECISIVE_SUPPORT_THRESHOLD, "support")
        if key == "entailment" else (DECISIVE_CONTRADICTION_THRESHOLD, "contradiction")
    )
    value = row[key]
    item = evidence[best_rank - 1]
    title = item.get("article_title") or item.get("claim_topic") or "Retrieved passage"
    explanation = f"DeBERTa scored this passage {value:.1%} for {label}. "
    if value < threshold:
        explanation += f"It falls short of the {threshold:.0%} strong-passage cutoff by {(threshold - value) * 100:.1f} percentage points."
        if verdict == "Supported":
            explanation += " The overall verdict uses the limited-support rule."
        elif verdict == "Refuted":
            explanation += " The overall verdict uses corroboration from multiple sources."
    else:
        explanation += f"It meets the {threshold:.0%} strong-passage cutoff for {label}."

    snippet = " ".join(evidence_passage(item).split())
    excerpt = f"<blockquote>{escape(snippet[:420])}{'…' if len(snippet) > 420 else ''}</blockquote>" if snippet else ""
    rows = []
    for rank in ranked:
        if rank == best_rank:
            continue
        other = evidence[rank - 1]
        other_title = other.get("article_title") or other.get("claim_topic") or "Retrieved passage"
        other_row = scores[rank]
        rows.append(
            f"<li><strong>Evidence #{rank}</strong> · {escape(str(other_title))}"
            f"<span>Support {other_row['entailment']:.1%} · "
            f"Contradiction {other_row['contradiction']:.1%} · Neutral {other_row['neutral']:.1%}</span></li>"
        )
    others = (
        f"<details{' open' if value < threshold else ''}><summary>Other evaluated passages</summary>"
        f"<ul>{''.join(rows)}</ul></details>"
        if rows else ""
    )
    return (
        '<section class="mv-card mv-passage-summary"><h3>Best evaluated passage</h3>'
        f'<p><strong>Evidence #{best_rank}</strong> · {escape(str(title))}</p>'
        f"{excerpt}<p>{escape(explanation)}</p>{reason_markup}{others}</section>"
    )


def format_live_sources(status, evidence, scores=None):
    selected = {}
    for item in evidence:
        name = item["source_api"]
        selected[name] = selected.get(name, 0) + 1
    lines = [
        "### Live source coverage",
        "",
        "Usable passages are ranked together across responding providers.",
        "",
        "| Provider | Lookup status | Records returned | Passages selected |",
        "|---|---|---:|---:|",
    ]
    for name, result in status.items():
        state = result["state"]
        label = {
            "ok": "Responded", "empty": "No records", "failed": "Unavailable",
            "partial": "Partial response", "skipped": "API key required",
        }[state]
        if state == "ok" and result.get("usable") == 0:
            label = "Context only"
        if result.get("detail") and state in {"failed", "partial"}:
            label += f" ({result['detail']})"
        if result.get("detail") in {"HTTP 401", "HTTP 403"} and name == "Google Fact Check Tools":
            label += " · Check Fact Check API key"
        lines.append(f"| {name} | {label} | {result['count']} | {selected.get(name, 0)} |")
    if any(result.get("matches") for result in status.values()):
        lines.extend([
            "", "### Top matches by provider", "",
            "Cosine match ranks retrieval results. DeBERTa support shows how strongly the evaluated passage supports the claim.",
            "", "| Provider | Article or record | Cosine match | DeBERTa support (%) | Use |",
            "|---|---|---:|---:|---|",
        ])
        selected_urls = {
            (item["source_api"], item.get("url")): rank
            for rank, item in enumerate(evidence, 1) if item.get("url")
        }
        scores = scores or {}
        for name, result in status.items():
            for index, match in enumerate(result.get("matches", [])):
                text = re.sub(r"</?[A-Za-z][^>]*>", "", unescape(match["title"]))
                title = escape(" ".join(text.split())).translate(
                    str.maketrans({"[": "&#91;", "]": "&#93;", "|": "&#124;", "\x60": "&#96;"})
                )
                url = str(match["url"] or "")
                parsed = urllib.parse.urlsplit(url)
                if parsed.scheme in {"http", "https"} and parsed.hostname:
                    safe_url = urllib.parse.quote(url, safe=":/?&=%#@+")
                    title = f"[{title}]({safe_url})"
                use = "Candidate"
                if match["context_only"]:
                    use = "Context only"
                elif (name, url) in selected_urls:
                    use = "**Selected**"
                provider = f"**{name}**" if index == 0 else ""
                similarity = match["similarity"]
                score = scores.get(selected_urls.get((name, url)))
                passage_support = f"{score['entailment']:.1%}" if score else "Not scored"
                lines.append(f"| {provider} | {title} | {similarity:.3f} | {passage_support} | {use} |")
    return "\n".join(lines) + "\n\n"


def get_curated_context(query):
    """Return related local passages for context after an empty live lookup."""
    try:
        candidates = get_rag_engine().retrieve_evidence(query, top_k=2)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Curated context unavailable ({type(exc).__name__})")
        return []
    return [
        item for item in candidates
        if item.get("similarity_score", 0) >= 0.35 and evidence_passage(item)
    ]


def verify_claim(claim: str, mode: str = "Curated Medical & Hinglish Dataset (6,694 Clinical Records)", google_api_key: str = "", gemini_api_key: str = "", *, chat_context=None, verification=None):
    """
    Orchestrates the 10-step verification workflow with dual-mode support:
    1. Local Curated Dataset (6,694 Clinical Records)
    2. Live Real-Time Retrieval (PubMed Central & Medical Consensus APIs)
    """
    if not claim or not claim.strip():
        placeholder_banner = result_card()
        return (
            placeholder_banner,
            "N/A",
            "N/A",
            "Please enter a claim to verify.",
            "N/A",
            "No claim submitted.",
            "",
            ""
        )

    # Step 4: Preprocess
    cleaned_claim = preprocess_text(claim)

    # Step 5: Detect Language
    lang = detect_language(claim)

    if verification is None:
        verification = {}
    gemini_key = effective_gemini_key(gemini_api_key)
    claim_context = verification.get("claim_context")
    if claim_context is None:
        claim_context = understand_claim(claim, gemini_key=gemini_key)
    retrieval_query = preprocess_text(claim_context.search_text) or cleaned_claim
    hypothesis = claim_context.hypothesis

    is_live = "Live" in mode
    live_status = verification.get("live_status", {})
    domain_confirmed = True
    if is_live:
        domain_signals = (health_keyword_decision(cleaned_claim), health_keyword_decision(retrieval_query))
        domain_confirmed = True in domain_signals
        # Search once when the domain is unclear. Missing evidence cannot resolve it.
        health_flag = domain_confirmed or False not in domain_signals
    else:
        engine = get_rag_engine() if "retrieved" not in verification else None
        health_flag = verification.get("health_flag")
        if health_flag is None:
            health_flag = is_health_related(cleaned_claim) or is_health_related(retrieval_query, rag_engine=engine)
    verification["health_flag"] = health_flag

    if not health_flag:
        verdict_data = {
            "verdict": "Non-Health Claim",
            "evidence_status": "Filtered before retrieval",
            "risk": "None",
            "confidence": 0.0,
            "stance": "none"
        }
        explanation = generate_explanation(claim, lang, False, verdict_data, [])
        banner_html = result_card(claim, "Not a medical claim", status="This verifier checks claims about health or medicine.", language=lang)
        return (
            banner_html,
            lang,
            "No (Filtered Out)",
            "Non-Health Claim",
            "None",
            explanation["summary_text"],
            "No retrieval performed for non-health query.",
            explanation["disclaimer"]
        )

    ai_diagnostics = []
    fresh_ai_summary = None
    if "retrieved" in verification:
        retrieved = verification["retrieved"]
        scores = verification["scores"]
    else:
        # In Live mode, only external APIs are queried. The 4k local dataset is completely bypassed.
        if is_live:
            live_status = {}
            retrieved = get_live_rag_engine().retrieve_live_evidence(
                retrieval_query,
                top_k=4,
                google_api_key=google_api_key,
                language_code=lang, source_status=live_status,
            )
        else:
            retrieved = engine.retrieve_evidence(retrieval_query, top_k=3)

        # Gemini's network request can run while local DeBERTa scores the same passages.
        if gemini_key and retrieved and hypothesis:
            review = {}
            with ThreadPoolExecutor(max_workers=1) as pool:
                ai_result = pool.submit(
                    synthesize_evidence, claim, claim_context.proposition, retrieved,
                    gemini_key=gemini_key, diagnostics=ai_diagnostics, review=review,
                )
                scores = verify_evidence(hypothesis, retrieved, MODERATE_SIMILARITY_THRESHOLD)
                fresh_ai_summary = (*ai_result.result(), review)
        else:
            scores = verify_evidence(hypothesis, retrieved, MODERATE_SIMILARITY_THRESHOLD) if hypothesis else {}
        # Keep a failed question interpretation retryable when Gemini is enabled.
        if hypothesis or not gemini_key:
            verification.update(
                claim_context=claim_context, hypothesis=hypothesis, retrieved=retrieved, scores=scores,
                live_status=live_status,
            )
        else:
            verification.clear()

    source_table = format_live_sources(live_status, retrieved, scores) if is_live else ""
    failed_sources = [name for name, detail in live_status.items() if detail["state"] in {"failed", "partial"}]
    if is_live and not retrieved:
        responded = any(detail["state"] in {"ok", "empty", "partial"} for detail in live_status.values())
        verdict = "Uncertain / Insufficient evidence"
        if failed_sources:
            reason = "Live retrieval incomplete." if responded else "Live sources unavailable."
            status = f"{reason} No usable evidence was returned. Try Refresh evidence or Curated mode."
            verification.clear()
        else:
            status = "No relevant evidence was found in live sources for this claim."
        context_items = get_curated_context(retrieval_query) if domain_confirmed else []
        context_answer = ""
        if context_items:
            source_table += "### Related curated context\n\nThese passages were retrieved from the local dataset after the live search. The Live verdict remains unchanged.\n\n"
            for index, item in enumerate(context_items, 1):
                title = escape(str(item.get("article_title") or item.get("claim_topic") or "Curated record"))
                title = title.replace("[", "&#91;").replace("]", "&#93;").replace("\n", " ")
                url = str(item.get("url") or "")
                parts = urllib.parse.urlsplit(url)
                if parts.scheme in {"http", "https"} and parts.hostname:
                    title = f"[{title}]({urllib.parse.quote(url, safe=':/?&=%#@+')})"
                passage = " ".join(evidence_passage(item).split())[:600]
                source_table += f"**Evidence #{index}** · {title}\n\n> {escape(passage)}\n\n"
            if gemini_key:
                findings, _, answer = synthesize_evidence(
                    claim, claim_context.proposition, context_items, gemini_key=gemini_key,
                )
                context_answer = answer or findings
            if not context_answer:
                context_answer = "Related passages from the curated dataset are available under Retrieved evidence."
        banner = result_card(claim, verdict, status=status, language=lang, mode=mode, context_method=claim_context.method,
                             curated_context=context_answer, ai_requested=bool(gemini_key) and not context_items,
                             ai_issue="The live search returned no usable passages for Gemini to review.")
        banner += passage_score_summary(verdict, [], {}, reason=status)
        return (banner, lang, "Yes (Health related)" if domain_confirmed else "Undetermined",
                verdict, "None", status, source_table,
                "This tool is for educational purposes only and does not constitute medical advice.")

    verdict_data = verification.get("verdict")
    if verdict_data is None:
        verdict_data = assess_verdict_and_risk(cleaned_claim, retrieved, nli_scores=scores)
        if not hypothesis:
            verdict_data["evidence_status"] = "The question could not be converted locally. Enter one checkable statement or enable Gemini."
        if verification:
            verification["verdict"] = verdict_data
    if "ai_summary" in verification:
        findings, gaps, ai_answer, review = verification["ai_summary"]
    elif fresh_ai_summary is not None:
        findings, gaps, ai_answer, review = fresh_ai_summary
        if verification and ai_answer:
            verification["ai_summary"] = fresh_ai_summary
    elif gemini_key:
        review = {}
        findings, gaps, ai_answer = synthesize_evidence(
            claim, claim_context.proposition, retrieved, gemini_key=gemini_key, diagnostics=ai_diagnostics, review=review,
        )
        if verification and ai_answer:
            verification["ai_summary"] = (findings, gaps, ai_answer, review)
    else:
        findings, gaps, ai_answer = "", "", ""
        review = {}

    if gemini_key:
        verdict_data = reconcile_gemini_review(verdict_data, review)

    if chat_context is not None:
        chat_context.update(claim=claim[:2000], evidence=ranked_passages(retrieved))

    # Step 9: Generate Explanation
    verdict_label = {"Supported": "entailment", "Refuted": "contradiction"}.get(verdict_data["verdict"])
    selected = max(scores, key=lambda index: scores[index][verdict_label]) - 1 if verdict_label and scores else 0
    display_evidence = retrieved[selected:selected + 1] + retrieved[:selected] + retrieved[selected + 1:]
    explanation = generate_explanation(claim, lang, True, verdict_data, display_evidence)

    # Show the passage driving a decisive verdict before other retrieved sources.
    top_item = display_evidence[0] if display_evidence else {}
    top_author = top_item.get("authors", "Medical Evaluators (Cochrane Collaboration)")
    top_source = top_item.get("source", "Clinical Evidence Base")
    top_source_tier = top_item.get("source_tier", "Verified Medical Source")
    top_credentials = top_item.get("author_credentials", "Peer-Reviewed Medical Researchers")
    top_url = top_item.get("url", "#")
    top_title = top_item.get("article_title", top_item.get("claim_topic", "Clinical Review"))
    top_journal = top_item.get("journal", "")
    top_citation = top_item.get("citation", "")
    top_date = top_item.get("date", "")
    top_explanation = top_item.get("clinical_explanation", top_item.get("evidence_text", ""))
    top_full_abstract = top_item.get("full_abstract", top_item.get("evidence_text", ""))

    def _quote_abstract(text: str, limit: int = 900) -> str:
        """Format the full article abstract in apostrophes, truncated cleanly."""
        if not text or len(text.strip()) < 20:
            return ""
        t = text.strip()
        if len(t) > limit:
            cut = t[:limit]
            lp = max(cut.rfind(". "), cut.rfind(".\n"))
            t = (cut[:lp + 1] if lp > limit * 0.6 else cut) + " [...]"
        return f'"{t}"'

    status = verdict_data["evidence_status"]
    if failed_sources:
        status = status.rstrip(".") + ". Some live sources were unavailable. See Retrieved evidence for details."

    banner_html = result_card(
        claim, verdict_data["verdict"], verdict_data["risk"],
        status=status, language=lang,
        mode=mode, source=top_item, scores=scores, ai_answer=ai_answer, ai_requested=bool(gemini_key),
        ai_issue=next(iter(ai_diagnostics), ""), context_method=claim_context.method,
    )

    banner_html += passage_score_summary(verdict_data["verdict"], retrieved, scores, reason=status)

    # ── Format Evidence Markdown with full abstracts in apostrophes ──────────
    evidence_md = "### Claim and evidence analysis\n\n"
    analysis_sections = []
    interpretation = claim_context.proposition or "No checkable proposition could be extracted."
    claim_details = f"{escape(interpretation)}\n\n**Interpreted by:** {escape(claim_context.method)}"
    if claim_context.description:
        claim_details += f"\n\n{escape(claim_context.description)}"
    analysis_sections.append(("Claim interpretation", claim_details))
    analysis_sections.append(("Search query", escape(retrieval_query)))
    if findings:
        analysis_sections.append(("What the evidence found", escape(findings)))
        if gaps:
            analysis_sections.append(("Evidence gaps", escape(gaps)))
    elif retrieved:
        rank = selected + 1
        if snippet := evidence_passage(top_item):
            excerpt = (
                f"**Evidence #{rank} · {escape(str(top_title))}**\n\n"
                f"> {escape(' '.join(snippet.split())[:450])}"
            )
            analysis_sections.append(("Closest evidence passage", excerpt))

    for heading, content in analysis_sections:
        evidence_md += (
            '<div class="mv-evidence-card mv-analysis-card">\n\n'
            f"#### {heading}\n\n{content}\n\n</div>\n\n"
        )
    if scores:
        evidence_md += "**DeBERTa verification**\n\n"
        evidence_md += "| Evidence | Supports | Contradicts | Neutral |\n|---|---:|---:|---:|\n"
        for index, row in scores.items():
            evidence_md += f"| #{index} | {row['entailment']:.1%} | {row['contradiction']:.1%} | {row['neutral']:.1%} |\n"
        evidence_md += "\n"
    elif retrieved:
        evidence_md += "DeBERTa produced no verification for the retrieved passages.\n\n"
    evidence_md += source_table

    # ── Helper: Format relevant excerpt sentences into highlighted markdown ──
    def _format_relevant_excerpt(item: dict, header_prefix: str = "") -> str:
        """Builds a highlighted markdown block showing the exact article sentences
        that are most relevant to the claim, ranked by per-sentence cosine similarity."""
        excerpts = item.get("relevant_excerpt", [])
        if not excerpts:
            return ""
        md = f"\n{header_prefix}### \U0001f4cc Exact Relevant Excerpt from Article\n\n"
        for i, ex in enumerate(excerpts, start=1):
            score_pct = f"{ex['score'] * 100:.1f}%"
            md += (
                f"> **Sentence {i}** (Cosine Match: `{ex['score']}` \u2248 {score_pct}):\n"
                f"> *\"{ex['sentence']}\"*\n>\n"
            )
        md += "\n"
        return md

    abstract_quoted = _quote_abstract(top_full_abstract)

    # Show the exact relevant excerpt from the top article right away
    evidence_md += _format_relevant_excerpt(top_item)

    if verdict_data["verdict"] == "Supported":
        evidence_md += (
            f"### 🟢 SCIENTIFICALLY SUPPORTED — CLINICAL EVIDENCE SUMMARY\n\n"
            f"> **✅ Verified Claim**: *\"{claim}\"*\n>\n"
            f"> **💡 How & When This Claim Is True**:\n"
            f"> {top_explanation}\n>\n"
        )
        if abstract_quoted:
            evidence_md += (
                f"> **📄 Full Article Abstract (from {top_source})**:\n"
                f"> {abstract_quoted}\n>\n"
            )
        evidence_md += (
            f"> **🧑‍⚕️ Authors / Researchers**: **{top_author}**\n"
            f"> **📋 Author Credentials**: {top_credentials}\n"
            f"> **{top_source_tier}**\n"
        )
        if top_journal:
            evidence_md += f"> **📰 Published In**: {top_journal}" + (f" ({top_date})" if top_date else "") + "\n"
        if top_citation:
            evidence_md += f"> **📚 Citation**: *{top_citation}*\n"
        evidence_md += (
            f"> **🔗 Official Article**: [{top_title}]({top_url})\n\n"
            f"---\n\n"
        )
    elif "Uncertain" in verdict_data["verdict"]:
        evidence_md += (
            f"### 🟡 NOT YET PROVEN — CLINICAL EVIDENCE INSUFFICIENT\n\n"
            f"> **⚠️ Investigated Claim**: *\"{claim}\"*\n>\n"
            f"> **🔬 Why This Is Uncertain / Not Proven Yet**:\n"
            f"> {top_explanation}\n>\n"
        )
        if abstract_quoted:
            evidence_md += (
                f"> **📄 Related Study Abstract (from {top_source})**:\n"
                f"> {abstract_quoted}\n>\n"
            )
        evidence_md += (
            f"> **🧑‍⚕️ Reviewed by**: **{top_author}**\n"
            f"> **📋 Credentials**: {top_credentials}\n"
            f"> **{top_source_tier}**\n"
        )
        if top_journal:
            evidence_md += f"> **📰 Published In**: {top_journal}" + (f" ({top_date})" if top_date else "") + "\n"
        if top_citation:
            evidence_md += f"> **📚 Citation**: *{top_citation}*\n"
        evidence_md += (
            f"> **🔗 Investigation Article**: [{top_title}]({top_url})\n\n"
            f"---\n\n"
        )
    elif "Refuted" in verdict_data["verdict"]:
        evidence_md += (
            f"### 🔴 REFUTED — DIRECTLY CONTRADICTED BY MEDICAL SCIENCE\n\n"
            f"> **❌ Disproved Claim**: *\"{claim}\"*\n>\n"
            f"> **🔬 Why This Claim Is Scientifically Refuted**:\n"
            f"> {top_explanation}\n>\n"
        )
        if abstract_quoted:
            evidence_md += (
                f"> **📄 Full Article Abstract (from {top_source})**:\n"
                f"> {abstract_quoted}\n>\n"
            )
        evidence_md += (
            f"> **🧑‍⚕️ Authors / Researchers**: **{top_author}**\n"
            f"> **📋 Credentials**: {top_credentials}\n"
            f"> **{top_source_tier}**\n"
        )
        if top_journal:
            evidence_md += f"> **📰 Published In**: {top_journal}" + (f" ({top_date})" if top_date else "") + "\n"
        if top_citation:
            evidence_md += f"> **📚 Citation**: *{top_citation}*\n"
        evidence_md += (
            f"> **🔗 Clinical Investigation**: [{top_title}]({top_url})\n\n"
            f"---\n\n"
        )
    else:
        evidence_md += (
            f"### 🔍 CLINICAL EVIDENCE STATUS: {verdict_data.get('verdict', 'INCONCLUSIVE').upper()}\n\n"
            f"> **🔎 Investigated Claim**: *\"{claim}\"*\n>\n"
            f"> **🔬 Clinical Summary**:\n"
            f"> {top_explanation or 'No direct conclusive clinical studies found matching this exact query.'}\n>\n"
        )
        if top_url and top_url != "#":
            evidence_md += f"> **🔗 Related Source Article**: [{top_title}]({top_url})\n\n"
        evidence_md += "---\n\n"

    # ── ALL RETRIEVED ARTICLES (ranked list with full abstracts) ─────────────
    evidence_md += f"### 📚 All Retrieved Clinical Articles [{mode}]\n\n"
    for evidence_index, item in enumerate(retrieved, 1):
        authors = item.get("authors", "Medical Research Team")
        credentials = item.get("author_credentials", "Peer-Reviewed Researchers")
        source_tier = item.get("source_tier", "Verified Medical Source")
        article_title = item.get("article_title", item.get("claim_topic", "Clinical Investigation"))
        journal = item.get("journal", item.get("source", ""))
        date = item.get("date", "")
        citation = item.get("citation", "")
        item_abstract = item.get("full_abstract", item.get("clinical_explanation", item.get("evidence_text", "")))
        abstract_q = _quote_abstract(item_abstract)

        evidence_md += '<div class="mv-evidence-card">\n\n'
        evidence_md += f"#### 🏷️ Evidence #{evidence_index}: [{article_title}]({item['url']})\n\n"
        evidence_md += f"| Field | Detail |\n|---|---|\n"
        evidence_md += f"| **Source stance label** | `{item.get('stance', 'N/A').upper()}` |\n"
        evidence_md += f"| **RAG Match Score** | `{item.get('similarity_score', 'N/A')}` |\n"
        evidence_md += f"| **🧑‍⚕️ Authors** | **{authors}** |\n"
        evidence_md += f"| **📋 Credentials** | {credentials} |\n"
        evidence_md += f"| **{source_tier}** | {item.get('source', '')} |\n"
        if journal:
            evidence_md += f"| **📰 Journal** | {journal}" + (f" ({date})" if date else "") + " |\n"
        if citation:
            evidence_md += f"| **📚 Citation** | *{citation}* |\n"
        evidence_md += f"| **🔗 Article Link** | [{article_title}]({item['url']}) |\n\n"

        if abstract_q:
            evidence_md += f"**\U0001f4c4 Full Article Abstract**:\n\n> {abstract_q}\n\n"

        # Show the exact relevant sentences from this article
        evidence_md += _format_relevant_excerpt(item)
        evidence_md += "\n\n</div>\n\n"

    return (
        banner_html,
        lang,
        "Undetermined" if is_live and not domain_confirmed and not scores else "Yes (Proceeded to Retrieval)",
        verdict_data["verdict"],
        verdict_data["risk"],
        explanation["summary_text"],
        evidence_md,
        explanation["disclaimer"]
    )


def verify_for_website(claim, mode, google_api_key="", gemini_api_key="", previous=None, *, refresh=False):
    # Session snapshots contain only fingerprints of credentials.
    claim_text = (claim or "").strip()
    gemini_key = effective_gemini_key(gemini_api_key)
    settings = (
        mode,
        sha256((google_api_key or "").strip().encode()).hexdigest(),
        sha256(gemini_key.encode()).hexdigest(),
    )
    previous = previous or {}
    entries = list(previous.get("entries", []))
    candidates = [entry for entry in entries if entry["settings"] == settings]
    matched = next((entry for entry in candidates if claim_text in entry["aliases"]), None)
    if matched is None and claim_text:
        comparable = [
            entry for entry in candidates
            if entry["verification"].get("scores") and len(entry["claim"]) <= 2000
        ]
        references = [{"id": index, "claim": entry["claim"]} for index, entry in enumerate(comparable)]
        index = match_claim_meaning(claim_text, references, gemini_key=gemini_key)
        if index is None:
            index = match_claim_locally(
                claim_proposition(claim_text),
                [entry["verification"].get("hypothesis", "") for entry in comparable],
            )
        if index is not None:
            matched = comparable[index]

    reused = matched is not None and not refresh
    verification = dict(matched["verification"]) if reused else {}
    keep_chat = reused and previous.get("active") == (settings, matched["claim"])
    context = {}
    result = verify_claim(
        claim, mode, google_api_key, gemini_key,
        chat_context=context, verification=verification,
    )

    active = None
    if matched is not None:
        entries.remove(matched)
    if verification:
        reference = matched["claim"] if matched is not None else claim_text
        prior_aliases = matched["aliases"] if matched is not None else ()
        aliases = tuple(dict.fromkeys((reference, claim_text, *prior_aliases)))[:8]
        entries.append({
            "settings": settings, "claim": reference, "aliases": aliases,
            "verification": verification,
        })
        active = (settings, reference)
    snapshot = {"entries": entries[-8:], "active": active}
    return (*result, context, gr.update() if keep_chat else [], snapshot)


def refresh_verification(claim, mode, google_api_key="", gemini_api_key="", previous=None):
    return verify_for_website(claim, mode, google_api_key, gemini_api_key, previous, refresh=True)


def chat_about_claim(question, history, context, gemini_api_key):
    question = (question or "").strip()
    transcript = []
    for item in history or []:
        role, content = item.get("role"), item.get("content")
        if role not in {"user", "assistant"}:
            continue
        if isinstance(content, list):
            content = " ".join(
                part["text"] for part in content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            )
        if isinstance(content, str) and content:
            transcript.append({"role": role, "content": content[:1600]})
    history = transcript
    if not question:
        return history, ""

    key = effective_gemini_key(gemini_api_key)
    if not key:
        reply = "Enter your Gemini API key above to ask a follow-up."
    elif not context:
        reply = "Verify a health claim first to give Gemini evidence to discuss."
    else:
        diagnostics = []
        response = answer_followup(question, context, history, gemini_key=key, diagnostics=diagnostics)
        reply = f"**Answered by AI**\n\n{escape(response)}" if response else next(
            iter(diagnostics), "Gemini did not return a usable answer."
        )
    return [*history, {"role": "user", "content": question[:1200]},
            {"role": "assistant", "content": reply}], ""


def create_demo():
    """Build the responsive MedVerify interface."""
    curated = "Curated Medical & Hinglish Dataset (6,694 Clinical Records)"
    live = "Live Real-Time External APIs (Google Fact Check, PubMed, Europe PMC, ClinicalTrials, WHO)"
    curated_examples = {
        "Regular physical activity can lower blood pressure.": "Supported",
        "HPV vaccination reduces the risk of abnormal tissue changes on the cervix.": "Supported",
        "Regular intake of selenium supplements prevents cancer.": "Refuted",
        "Green tea reduces the risk of dying from cancer.": "Refuted",
        "Face masks reduce coronavirus infections when many people wear them.": "Uncertain",
        "Regular vitamin C intake prevents common colds.": "Uncertain",
    }
    examples = [
        "Can masks reduce corona infections when worn by a large proportion of the population?",
        "Sugar khane se diabetes hota hai",
        "Kya turmeric se cancer theek ho sakta hai",
        "Can vinegar help prevent COVID-19?",
        "Pineapple reduces acidity",
        "Antibiotics cure the common cold.",
        "Vitamin C prevents all colds.",
        "The measles vaccine causes autism.",
        "Walking regularly can help lower blood pressure.",
        "Honey can help relieve a cough in children older than one year.",
        "Kya coffee peene se blood pressure badhta hai?",
        "Roz walk karne se diabetes ka risk kam hota hai.",
        "Kya antibiotics se viral cold theek hota hai?",
        "Haldi lagane se baal jhadna band ho jata hai.",
        "क्या नमक कम खाने से रक्तचाप कम होता है?",
        "क्या शहद से खांसी में राहत मिलती है?",
        "क्या व्यायाम से नींद बेहतर होती है?",
    ]

    example_choices = [
        (f"Curated {verdict} · {claim}", claim) for claim, verdict in curated_examples.items()
    ] + [(claim, claim) for claim in examples]

    def choose_example(value):
        return value or gr.update(), curated if value in curated_examples else gr.update()

    art_path = Path(__file__).with_name("medverify-heart.png")
    art = ""
    if art_path.is_file():
        art_data = b64encode(art_path.read_bytes()).decode("ascii")
        art = f'<img class="mv-heart" src="data:image/png;base64,{art_data}" alt="" aria-hidden="true">'
    css = Path(__file__).with_name("medverify.css").read_text(encoding="utf-8")
    legacy_css = {"css": css} if int(gr.__version__.split(".")[0]) < 6 else {}

    with gr.Blocks(title="MedVerify AI | Health Claim Verification", **legacy_css) as demo:
        gr.HTML("""
            <nav class="mv-nav" aria-label="Site navigation">
                <a class="mv-brand" href="#mv-hero-shell"><span class="mv-mark" aria-hidden="true">✚</span>MedVerify AI</a>
                <div class="mv-nav-links">
                    <a href="#verifier">Verify a claim</a>
                    <a href="#mv-details">Evidence</a>
                    <a href="#how-it-works">How it works</a>
                </div>
            </nav>
        """, elem_id="mv-header")
        gr.HTML(f"""
            <section class="mv-hero">
                <h1>MEDVERIFY</h1>
                <div class="mv-hero-meta">
                    <p>Evidence-grounded medical claim verification</p>
                    <span>EN · HI · HINGLISH</span>
                </div>
                <div class="mv-hero-figure">
                    <div class="mv-hero-art">{art}</div>
                    <a class="mv-cta" href="#verifier">Verify a Claim ↓</a>
                </div>
                <div class="mv-hero-stat">
                    <strong>6,694</strong>
                    <span>Curated records</span>
                    <p>Curated and live retrieval with local mDeBERTa-v3 verification.</p>
                </div>
            </section>
        """, elem_id="mv-hero-shell")

        with gr.Column(elem_id="verifier"):
            with gr.Column(elem_id="mv-controls"):
                gr.Markdown("## Check a health claim")
                with gr.Row(elem_id="mv-input-row"):
                    with gr.Column(scale=3, min_width=270):
                        claim_input = gr.Textbox(
                            label="Health claim",
                            placeholder="Enter a claim in English, Hindi, or Hinglish",
                            lines=4,
                        )
                    with gr.Column(scale=2, min_width=225):
                        examples_input = gr.Dropdown(
                            choices=example_choices, value=None, label="Example claims",
                            info="Verdict labels were checked in curated mode with Gemini off.",
                            filterable=False, elem_id="mv-examples",
                        )
                    with gr.Column(scale=2, min_width=210):
                        mode_selector = gr.Radio(
                            choices=[("Curated medical dataset", curated), ("Live biomedical sources", live)],
                            value=curated, label="Retrieval mode", elem_id="mv-mode",
                        )
                        gemini_key_input = gr.Textbox(label="Gemini API key", type="password", visible=False)
                        with gr.Accordion("Optional Google Fact Check API key", open=False):
                            google_key_input = gr.Textbox(label="Google Fact Check API key", type="password")
                gr.HTML(
                    '<div class="mv-health-line" aria-hidden="true">'
                    '<span class="mv-health-trace"></span></div>'
                    '<div class="mv-verification-status" role="status"></div>',
                    elem_id="mv-health-line",
                )
                with gr.Row(elem_id="mv-actions"):
                    refresh_btn = gr.Button("Refresh evidence", elem_id="mv-refresh")
                    verify_btn = gr.Button("Verify claim", variant="primary", elem_id="mv-submit")

            verdict_banner = gr.HTML(result_card(), elem_id="mv-result")
            lang_output = gr.Textbox(visible=False)
            health_output = gr.Textbox(visible=False)
            verdict_output = gr.Textbox(visible=False)
            risk_output = gr.Textbox(visible=False)
            with gr.Tabs(elem_id="mv-details"):
                with gr.Tab("Retrieved evidence"):
                    evidence_output = gr.Markdown(elem_id="mv-evidence")
                with gr.Tab("Clinical summary"):
                    explanation_output = gr.Markdown()
                with gr.Tab("Gemini chatbot"):
                    gr.Markdown("Ask a follow-up about the last verified claim or its evidence.")
                    claim_chat = gr.Chatbot(label="Claim conversation", height=320)
                    followup_input = gr.Textbox(label="Follow-up question", placeholder="What evidence supports this result?")
                    followup_button = gr.Button("Ask Gemini")
            chat_context = gr.State({})
            verification_snapshot = gr.State({})
            disclaimer_output = gr.Markdown(elem_id="mv-disclaimer")

        gr.HTML("""
            <section class="mv-flow" aria-labelledby="mv-flow-title">
                <div class="mv-flow-header">
                    <div>
                        <h2 id="mv-flow-title">How the multilingual API works</h2>
                        <p>Follow a claim from the text you enter to the evidence and verdict you see.</p>
                    </div>
                </div>
                <input class="mv-flow-toggle" type="checkbox" id="mv-flow-pause">
                <label class="mv-flow-play" for="mv-flow-pause">Pause animation</label>
                <ol class="mv-flow-steps">
                    <li>
                        <span class="mv-flow-index" aria-hidden="true">01</span>
                        <h3>Understand the claim</h3>
                        <p>The API cleans the text, detects English, Hindi, or Hinglish, and checks that the claim is health-related. Gemini can help interpret the wording when enabled.</p>
                        <p class="mv-flow-detail">Input · Health claim</p>
                    </li>
                    <li>
                        <span class="mv-flow-index" aria-hidden="true">02</span>
                        <h3>Retrieve evidence</h3>
                        <p>Multilingual embeddings rank passages by meaning. Curated mode reuses a cached index of 6,694 records. Live mode searches external biomedical sources.</p>
                        <p class="mv-flow-detail">Optimization · Cached embeddings</p>
                    </li>
                    <li>
                        <span class="mv-flow-index" aria-hidden="true">03</span>
                        <h3>Verify with DeBERTa</h3>
                        <p>Local mDeBERTa compares the claim with relevant passages in a batch and scores support, contradiction, and neutrality. The verdict can remain uncertain.</p>
                        <p class="mv-flow-detail">Optimization · Batched inference</p>
                    </li>
                    <li>
                        <span class="mv-flow-index" aria-hidden="true">04</span>
                        <h3>Return the result</h3>
                        <p>The API returns a verdict, scores, and sources. With a Gemini key, it also shows an AI answer and lets you ask follow-up questions about the evidence.</p>
                        <p class="mv-flow-detail">Output · Verdict and sources</p>
                    </li>
                </ol>
            </section>
        """, elem_id="how-it-works")

        examples_input.change(choose_example, examples_input, [claim_input, mode_selector], queue=False)
        verify_inputs = [claim_input, mode_selector, google_key_input, gemini_key_input, verification_snapshot]
        verify_outputs = [
            verdict_banner, lang_output, health_output, verdict_output, risk_output,
            explanation_output, evidence_output, disclaimer_output, chat_context, claim_chat, verification_snapshot,
        ]
        start_trace = """(...values) => {
            const trace = document.getElementById("mv-health-line");
            if (trace) {
                trace.dataset.pending = String(Number(trace.dataset.pending || 0) + 1);
                trace.classList.add("mv-verifying");
                const status = trace.querySelector(".mv-verification-status");
                if (status) status.textContent = "Verifying claim…";
            }
            return values;
        }"""
        stop_trace = """() => {
            const trace = document.getElementById("mv-health-line");
            if (trace) {
                const pending = Math.max(0, Number(trace.dataset.pending || 0) - 1);
                trace.dataset.pending = String(pending);
                trace.classList.toggle("mv-verifying", pending > 0);
                const status = trace.querySelector(".mv-verification-status");
                if (status && !pending) status.textContent = "";
            }
        }"""
        for trigger, callback, api_name in (
            (verify_btn.click, verify_for_website, "verify_claim"),
            (claim_input.submit, verify_for_website, False),
            (refresh_btn.click, refresh_verification, "refresh_evidence"),
        ):
            event = trigger(callback, verify_inputs, verify_outputs, api_name=api_name,
                            concurrency_id="verification", js=start_trace, show_progress="hidden",
                            trigger_mode="once")
            event.then(fn=None, js=stop_trace, queue=False, api_name=False)
        chat_inputs = [followup_input, claim_chat, chat_context, gemini_key_input]
        chat_outputs = [claim_chat, followup_input]
        followup_button.click(chat_about_claim, chat_inputs, chat_outputs, api_name="chat_about_claim")
        followup_input.submit(chat_about_claim, chat_inputs, chat_outputs, api_name=False)

    return demo


if __name__ == "__main__":
    demo = create_demo()
    css = Path(__file__).with_name("medverify.css").read_text(encoding="utf-8")
    appearance = {"css": css, "footer_links": ["api"]} if int(gr.__version__.split(".")[0]) >= 6 else {}
    demo.launch(
        server_name="0.0.0.0" if os.getenv("SPACE_ID") or os.getenv("RENDER") else "127.0.0.1",
        server_port=int(os.getenv("PORT", "7860")) if os.getenv("RENDER") else 7860,
        share=False,
        **appearance,
    )
