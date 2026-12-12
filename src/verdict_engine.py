"""
Verdict and Explanation Engine Module
Determines scientific verification verdict, assesses health risk levels,
and formats rich educational explanations with:
  - Full article abstracts in blockquotes
  - Doctor/researcher credentials
  - Source credibility tier
  - Direct article links
"""

import re
from math import fsum, isclose
from typing import List, Dict, Any

# Dangerous medical advice indicators that elevate risk to Very High
DANGEROUS_PATTERNS = [
    "stop chemo", "skip chemo", "stop insulin", "no insulin", "avoid vaccine",
    "do not vaccinate", "don't vaccinate", "dawai band", "chemo mat lo",
    "insulin mat lo", "teeka mat lagao", "toxic", "bleach", "gomutra cure"
]

HIGH_SIMILARITY_THRESHOLD = 0.35
MODERATE_SIMILARITY_THRESHOLD = 0.22
DECISIVE_SUPPORT_THRESHOLD = 0.60
DECISIVE_CONTRADICTION_THRESHOLD = 0.60
MINIMUM_MEAN_SUPPORT = 0.15
MINIMUM_MEAN_CONTRADICTION = 0.20


def _is_contradictory(row):
    return row["contradiction"] > max(row["entailment"], row.get("neutral", 0.0), 0.5)


def _independent_contradictions(evidence, scores):
    seen = set()
    count = 0
    for rank, row in scores.items():
        if not _is_contradictory(row):
            continue
        item = evidence[rank - 1]
        title = item.get("article_title") or item.get("claim_topic") or ""
        keys = {
            ("title", " ".join(re.findall(r"\w+", title.casefold()))),
            ("doi", (item.get("doi") or "").lower().removeprefix("https://doi.org/")),
            ("url", (item.get("url") or "").split("?", 1)[0].rstrip("/")),
        }
        keys = {(kind, value) for kind, value in keys if value}
        if not keys:
            continue
        duplicate = bool(keys & seen)
        seen.update(keys)
        count += not duplicate
    return count


def assess_verdict_and_risk(claim: str, retrieved_evidence: List[Dict[str, Any]], *, nli_scores=None) -> Dict[str, Any]:
    """
    Evaluates verdict, evidence status, and risk level based on retrieved evidence.
    """
    if not retrieved_evidence or len(retrieved_evidence) == 0:
        return {
            "verdict": "Uncertain / Insufficient evidence",
            "evidence_status": "No matching clinical documents found",
            "risk": "Medium",
            "confidence": 0.0,
            "stance": "none"
        }

    top_evidence = retrieved_evidence[0]
    top_score = top_evidence.get("similarity_score", 0.0)
    top_stance = top_evidence.get("stance", "").strip().lower()
    top_topic = top_evidence.get("claim_topic", "").strip().lower()

    # A strong passage can support or contradict the proposition. Opposing
    # passages, unavailable scores, and neutral evidence all require abstention.
    if nli_scores is not None and top_score >= MODERATE_SIMILARITY_THRESHOLD:
        support = max((row["entailment"] for row in nli_scores.values()), default=0.0)
        contradiction = max((row["contradiction"] for row in nli_scores.values()), default=0.0)
        mean_support = fsum(row["entailment"] for row in nli_scores.values()) / len(nli_scores) if nli_scores else 0.0
        mean_contradiction = (
            fsum(row["contradiction"] for row in nli_scores.values()) / len(nli_scores)
            if nli_scores else 0.0
        )
        averages_tie = isclose(mean_support, mean_contradiction, rel_tol=0, abs_tol=1e-12)
        support_leads = mean_support > mean_contradiction and not averages_tie
        support_qualifies = support_leads and mean_support >= MINIMUM_MEAN_SUPPORT
        contradiction_qualifies = not support_leads and mean_contradiction >= MINIMUM_MEAN_CONTRADICTION
        verdict = "Uncertain / Insufficient evidence"
        evidence_status = "DeBERTa found no decisive relationship to the claim"
        stance, risk = "uncertain", "Medium"
        if not nli_scores:
            evidence_status = "DeBERTa verification did not run"
        elif support >= DECISIVE_SUPPORT_THRESHOLD and contradiction >= DECISIVE_CONTRADICTION_THRESHOLD:
            evidence_status = "DeBERTa identified conflicting passages"
        elif support_qualifies and support >= DECISIVE_SUPPORT_THRESHOLD:
            verdict, stance, risk = "Supported", "supports", "Low"
            evidence_status = "DeBERTa identified a passage that supports the claim"
        elif contradiction_qualifies and contradiction >= DECISIVE_CONTRADICTION_THRESHOLD:
            verdict, stance = "Refuted", "refutes"
            risk = "Very High" if any(pattern in claim.lower() for pattern in DANGEROUS_PATTERNS) else "High"
            evidence_status = "DeBERTa identified a passage that contradicts the claim"
        elif (contradiction_qualifies
              and _independent_contradictions(retrieved_evidence, nli_scores) >= 2):
            verdict, stance, risk = "Refuted", "refutes", "High"
            evidence_status = (
                f"Multiple distinct sources contradict the claim "
                f"({mean_contradiction:.1%} average contradiction)."
            )
        elif support_qualifies:
            verdict, stance = "Supported", "supports"
            evidence_status = f"Limited model support ({mean_support:.1%} average across evaluated passages)"
        return {
            "verdict": verdict,
            "evidence_status": evidence_status,
            "risk": risk,
            "confidence": max(support, contradiction),
            "stance": stance,
        }

    # Conflict detection: same topic, opposing stances, close scores
    has_conflict = any(
        item.get("claim_topic", "").strip().lower() == top_topic
        and item.get("stance", "").strip().lower() != top_stance
        and (top_score - item.get("similarity_score", 0.0)) <= 0.12
        and item.get("similarity_score", 0.0) >= MODERATE_SIMILARITY_THRESHOLD
        for item in retrieved_evidence[1:]
    )

    if top_score < MODERATE_SIMILARITY_THRESHOLD:
        verdict = "Uncertain / Insufficient evidence"
        evidence_status = "No relevant clinical evidence found in trusted repository"
        risk = "Medium"
    elif has_conflict:
        verdict = "Uncertain / Insufficient evidence"
        evidence_status = "Conflicting clinical evidence found among top sources"
        risk = "Medium"
    elif top_score >= HIGH_SIMILARITY_THRESHOLD:
        if top_stance == "refutes":
            verdict = "Refuted"
            evidence_status = "Directly refuted by reputable clinical evidence"
            claim_lower = claim.lower()
            is_dangerous = any(pat in claim_lower for pat in DANGEROUS_PATTERNS)
            risk = "Very High" if is_dangerous else "High"
        elif top_stance == "supports":
            verdict = "Supported"
            evidence_status = "Corroborated by verified medical sources"
            risk = "Low"
        else:
            verdict = "Uncertain / Insufficient evidence"
            evidence_status = "Evidence stance inconclusive"
            risk = "Medium"
    else:
        verdict = "Uncertain / Insufficient evidence"
        evidence_status = "Moderate similarity; insufficient clinical evidence"
        risk = "Medium"

    return {
        "verdict": verdict,
        "evidence_status": evidence_status,
        "risk": risk,
        "confidence": top_score,
        "stance": top_stance
    }


def _format_abstract_block(abstract: str, max_chars: int = 1000) -> str:
    """
    Formats a full article abstract into a clean quoted blockquote block.
    Truncates gracefully and always wraps in apostrophes as requested.
    """
    if not abstract or len(abstract.strip()) < 20:
        return ""
    text = abstract.strip()
    if len(text) > max_chars:
        # Cut at last full sentence within limit
        cut = text[:max_chars]
        last_period = max(cut.rfind(". "), cut.rfind(".\n"))
        if last_period > max_chars * 0.6:
            text = cut[:last_period + 1] + " [...]"
        else:
            text = cut + " [...]"
    # Wrap in apostrophes (as user requested)
    return f'"{text}"'


def generate_explanation(
    original_claim: str,
    detected_language: str,
    is_health: bool,
    verdict_data: Dict[str, Any],
    retrieved_evidence: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Generates rich educational explanation with full article abstract in quotes,
    doctor/researcher credentials, source tier, and direct article links.
    """
    verdict = verdict_data["verdict"]
    risk = verdict_data["risk"]
    evidence_status = verdict_data["evidence_status"]

    if not is_health:
        summary_text = (
            "The claim was classified as **NOT health-related**. "
            "Our medical verification engine only processes health, medical, or clinical statements. "
            "No clinical retrieval was performed."
        )
        return {
            "original_claim": original_claim,
            "detected_language": detected_language,
            "is_health_related": False,
            "verdict": "Non-Health Claim",
            "evidence_status": "Not Applicable",
            "risk": "None",
            "summary_text": summary_text,
            "retrieved_evidence": [],
            "disclaimer": "This tool is for educational purposes only and does not constitute medical advice."
        }

    # Verdict-specific framing
    if verdict == "Supported":
        condition_header = "✅ **Passage supporting the claim**"
    elif verdict == "Refuted":
        condition_header = "❌ **Passage contradicting the claim**"
    else:
        condition_header = "⚠️ **Retrieved passage for context**"

    top_evidence = retrieved_evidence[0] if retrieved_evidence else {}

    # Source metadata
    evaluators = top_evidence.get("authors", "Medical Fact-Checking Team")
    credentials = top_evidence.get("author_credentials", "Peer-Reviewed Medical Researchers")
    source_tier = top_evidence.get("source_tier", "Verified Medical Source")
    rag_source = top_evidence.get("source", "Clinical Evidence Base")
    journal = top_evidence.get("journal", "")
    article_link = top_evidence.get("url", "#")
    article_title = top_evidence.get("article_title", top_evidence.get("claim_topic", "Clinical Evidence Review"))
    citation = top_evidence.get("citation", "")
    pub_date = top_evidence.get("date", "")

    # Full abstract in apostrophes
    full_abstract = top_evidence.get("full_abstract", top_evidence.get("evidence_text", ""))
    abstract_block = _format_abstract_block(full_abstract)

    # Build rich explanation
    summary_lines = [
        f"### 📋 Scientific Verdict: **{verdict}** (Risk Level: `{risk}`)",
        f"",
        f"{evidence_status}. The passage below is from **{rag_source}**.",
        f"",
        f"{condition_header}",
    ]

    if abstract_block:
        summary_lines += [
            f"> {abstract_block}",
            f">",
        ]

    summary_lines += [
        f"",
        f"---",
        f"",
        f"**🧑‍⚕️ Source authors**: **{evaluators}**",
        f"**📋 Author Credentials**: {credentials}",
        f"**{source_tier}**",
    ]

    if journal:
        summary_lines.append(f"**📰 Published In**: {journal}" + (f" ({pub_date})" if pub_date else ""))

    if citation:
        summary_lines.append(f"**📚 Full Citation**: *{citation}*")

    summary_lines += [
        f"**🔗 Source Article**: [{article_title}]({article_link})",
        f"**📊 RAG Semantic Similarity Score**: `{top_evidence.get('similarity_score', 'N/A')}`",
        f"",
        f"> ⚠️ *This verification is retrieved from peer-reviewed evidence and is for educational purposes only.*",
        f"> *Always consult a licensed medical professional for personal clinical advice.*",
    ]

    summary_text = "\n".join(summary_lines)

    return {
        "original_claim": original_claim,
        "detected_language": detected_language,
        "is_health_related": True,
        "verdict": verdict,
        "evidence_status": evidence_status,
        "risk": risk,
        "summary_text": summary_text,
        "retrieved_evidence": retrieved_evidence,
        "disclaimer": (
            "This tool is for educational purposes and is NOT medical advice. "
            "Consult a certified medical professional for diagnosis and treatment."
        )
    }


def reconcile_gemini_review(verdict_data, review, nli_scores):
    verdict = verdict_data["verdict"]
    if verdict not in ("Supported", "Refuted"):
        return verdict_data

    result = dict(verdict_data)
    label = {"Supported": "entailment", "Refuted": "contradiction"}[verdict]
    threshold = DECISIVE_SUPPORT_THRESHOLD if verdict == "Supported" else DECISIVE_CONTRADICTION_THRESHOLD
    if verdict == "Supported" and not any(
        row["entailment"] >= DECISIVE_SUPPORT_THRESHOLD for row in nli_scores.values()
    ):
        threshold = MINIMUM_MEAN_SUPPORT
    corroborated_refutation = verdict == "Refuted" and all(
        row["contradiction"] < DECISIVE_CONTRADICTION_THRESHOLD for row in nli_scores.values()
    )
    if review.get("stance") == verdict and any(
        (_is_contradictory(nli_scores[rank]) if corroborated_refutation
         else nli_scores[rank][label] >= threshold)
        for rank in review["ranks"] if rank in nli_scores
    ):
        if threshold == MINIMUM_MEAN_SUPPORT:
            result["evidence_status"] += ". Gemini also found supporting evidence."
        else:
            result["evidence_status"] = f"Gemini and DeBERTa agree on evidence for {verdict.lower()}"
    elif (verdict == "Supported" and review.get("stance") in {"Uncertain", "Supported"}
          and nli_scores and (mean_support := fsum(row["entailment"] for row in nli_scores.values())
                              / len(nli_scores)) >= MINIMUM_MEAN_SUPPORT):
        detail = ("Gemini found the passages inconclusive."
                  if review["stance"] == "Uncertain"
                  else "Gemini highlighted different supporting passages.")
        result["evidence_status"] = f"Limited model support ({mean_support:.1%} average). {detail}"
        result["risk"] = "Medium"
    elif not review:
        result["evidence_status"] += ". Gemini evidence review was unavailable."
    else:
        gemini_stance = review.get("stance")
        if gemini_stance == "Uncertain":
            reason = f"DeBERTa provisionally marked the claim {verdict.lower()}, but Gemini found the passages inconclusive."
        elif gemini_stance != verdict:
            reason = f"DeBERTa provisionally marked the claim {verdict.lower()}, but Gemini's review marked it {str(gemini_stance).lower()}."
        else:
            reason = "Gemini and DeBERTa reached the same verdict using different passages."
        result.update(
            verdict="Uncertain / Insufficient evidence",
            evidence_status=reason,
            stance="uncertain",
            risk="Medium" if verdict_data["risk"] == "Low" else verdict_data["risk"],
        )
    return result
