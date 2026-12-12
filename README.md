---
title: MedVerify
emoji: "🩺"
colorFrom: gray
colorTo: green
sdk: gradio
sdk_version: 6.30.0
python_version: "3.11"
app_file: src/app.py
preload_from_hub:
  - MoritzLaurer/mDeBERTa-v3-base-mnli-xnli config.json,model.safetensors,tokenizer.json,tokenizer_config.json,special_tokens_map.json,spm.model,added_tokens.json
---

# 🩺 MedVerify

**Evidence-grounded health claim verification in English, Hindi (हिन्दी), and Hinglish.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Interface](https://img.shields.io/badge/Interface-Gradio-F97316)
![Retrieval](https://img.shields.io/badge/Retrieval-MiniLM%20%2B%20FAISS-13795B)
![Verification](https://img.shields.io/badge/Verification-mDeBERTa-485FC7)

[Architecture](#architecture) · [How verdicts work](#how-verdicts-work) · [Quick start](#quick-start) · [Project structure](#project-structure)

Enter a health claim or select an example. MedVerify retrieves related passages, compares each one with the claim, and shows source links and passage-level scores behind its verdict.

## Architecture

| | Curated mode | Live mode |
|---|---|---|
| **Searches** | 6,694 records in the bundled evidence index | PubMed Central, Europe PMC, ClinicalTrials.gov, WHO IRIS, and optional Google Fact Check Tools |
| **Retrieval** | Multilingual MiniLM and a FAISS index with precomputed embeddings | Providers queried in parallel. MiniLM ranks candidate passages across responding providers |
| **Evidence display** | Ranked articles, excerpts, and source links | Provider status, top matches, and selected passages |
| **Empty search** | **Uncertain** when evidence is insufficient | **Uncertain**, with related curated context when available |

```mermaid
flowchart LR
    A["Health claim"] --> B["Interpret claim"]
    B --> C{"Retrieval mode"}
    C --> D["Curated MiniLM and FAISS index"]
    C --> E["Live provider search"]
    D --> G["Select eligible passages"]
    E --> F["Rank and deduplicate"]
    F --> G
    G --> H["mDeBERTa passage scoring"]
    G -. "Optional" .-> I["Gemini evidence review"]
    H --> J["Verdict and source links"]
    I --> J
```

### Live sources

| Provider | What MedVerify uses |
|---|---|
| **NCBI PubMed Central** | Biomedical literature and available abstracts |
| **Europe PMC** | Indexed literature and abstracts. An EMBL-EBI search fallback can surface context during service failures |
| **ClinicalTrials.gov** | Trial registration summaries shown as context |
| **WHO IRIS** | WHO repository records and available summaries |
| **Google Fact Check Tools** | Published claim reviews when configured with its own API key |

Before verdict scoring, Live mode deduplicates papers using DOI, normalized title, or URL. The provider table shows which records were selected, which remained candidates, and which were context only.

## How verdicts work

- **Support, Contradiction, and Uncertainty** are the averages of mDeBERTa's entailment, contradiction, and neutral scores across eligible passages.
- **Supported** can come from a strongly supportive passage or an average support score of at least 15% when no passage reaches the strong contradiction threshold. The app labels the lower-threshold route **Limited model support**.
- **Refuted** can come from a passage with at least 80% contradiction, or from average contradiction above 20% when two distinct articles each have a passage with a dominant contradiction score above 50%. These rules also check for strong support. Strong evidence on both sides, or insufficient evidence, yields **Uncertain**.
- **Optional Gemini review** can help interpret the claim and provide a cited answer. A usable Gemini review that disagrees with a provisional verdict can change it to **Uncertain**. In either mode, an inconclusive review or a review citing different supporting passages can leave **Supported** with a **Limited model support** note when average support is at least 15%. An explicitly opposing review can still lead to **Uncertain**.

MedVerify is a research prototype for reviewing retrieved evidence. Its score circles describe the model's assessment of passages. Repository naming does not establish benchmark performance.

## Quick start

```bash
git clone https://github.com/aman2428cseaiml1702/MedVerify-accuracy-67-percent.git
cd MedVerify-accuracy-67-percent
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` on macOS/Linux.

```bash
python -m pip install -r requirements.txt
python -m src.app
```

Open [MedVerify on localhost](http://127.0.0.1:7860/). MiniLM may download on first use. Passage scoring loads mDeBERTa from the local Hugging Face cache, so on a fresh machine, download it once with:

```bash
hf download MoritzLaurer/mDeBERTa-v3-base-mnli-xnli
```

### Curated mode setup

Curated mode is ready to use with the bundled 6,694 records and matching MiniLM embeddings. The public export excludes 2,000 MEDIQ records and the original source workbook, which contains that subset. The dataset preparation script can use a locally supplied workbook when it is available.

### Optional API keys

Set Gemini in a local `.env` file. Google Fact Check also has a password field in the form:

```dotenv
GEMINI_API_KEY=
GOOGLE_FACTCHECK_API_KEY=
```

Gemini and Google Fact Check use separate credentials. With a Gemini key, the app sends the claim and relevant passages to Gemini for interpretation or review.

## Project structure

```text
MedVerify/
├── data/
│   ├── evidence_dataset.csv      Bundled curated evidence index
│   └── evidence_embeddings.npy  Matching MiniLM embeddings
├── src/
│   ├── app.py                   Gradio interface and verification workflow
│   ├── claim_analysis.py        Claim interpretation, mDeBERTa, and Gemini review
│   ├── live_retriever.py        Biomedical API connectors
│   ├── rag_engine.py            Semantic retrieval and candidate ranking
│   ├── verdict_engine.py        Verdict and uncertainty rules
│   └── medverify.css            Interface styling
├── scripts/                   Dataset and notebook preparation
├── Multilingual_Healthcare_Misinformation_RAG.ipynb
├── tests/
│   └── test_pipeline.py         Pipeline checks
└── requirements.txt
```

## Deployment

[Run MedVerify on Hugging Face Spaces with a Vercel URL](deploy/README.md).
