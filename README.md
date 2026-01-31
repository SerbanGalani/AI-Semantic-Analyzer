# AI Semantic Analyzer v6.1.1 (Academic English Version)

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9+-blue.svg" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/Version-6.1.1-green.svg" alt="Version 6.1.1">
  <img src="https://img.shields.io/badge/Scope-Academic%20Research-orange.svg" alt="Academic Research">
</p>

An NLP-powered semantic analysis system designed for **academic research** to identify, classify, and quantify **artificial intelligence adoption** in Fortune 500 company annual reports (2020–2025).

---

## Language Version and Scope

This branch (`english-academic`) contains the **fully translated academic English version** of the AI Semantic Analyzer, including:

* code comments
* docstrings
* user-facing CLI text

No functional code changes or refactoring were performed.

The **original Romanian implementation** is preserved in the `main` branch.

---

## 1. Overview

The AI Semantic Analyzer is a modular natural language processing system developed for **doctoral-level research** and empirical studies on corporate AI adoption.
It combines **rule-based pattern detection** with **transformer-based semantic similarity analysis** to extract and evaluate AI-related disclosures from large volumes of corporate documents.

The system outputs a **multi-dimensional AI Adoption Index**, enabling longitudinal, cross-company, and cross-industry comparisons.

**Intended use cases:**

* doctoral dissertations
* journal articles
* conference papers
* replication and reproducibility studies

---

## 2. Project Structure

```
AI-Semantic-Analyzer/
│
├── ai_analyzer_v6_1_main.py      # Application entry point
├── ai_analyzer_v6_1_menu.py      # Interactive CLI menu
├── ai_analyzer_v6_1_module1.py   # Configuration, data structures, database layer
├── ai_analyzer_v6_1_module2.py   # PDF parsing and AI reference detection
├── ai_analyzer_v6_1_module3.py   # Deduplication, sentiment analysis, index calculation
├── ai_analyzer_v6_1_module4.py   # Export and visualization utilities
│
├── requirements.txt
├── analyzer_config_v6.json       # Auto-generated configuration
├── Results_v6/                   # Output directory (default)
└── PDFs/                         # Input documents (user-defined)
```

---

## 3. Installation and Execution

### Requirements

* Python ≥ 3.9
* Recommended: ≥ 8 GB RAM
* Optional GPU for faster embedding computation

### Installation

```bash
pip install -r requirements.txt
```

### Execution

```bash
python ai_analyzer_v6_1_main.py
```

On first execution, the system prompts for:

1. input PDF directory
2. optional Fortune 500 metadata file
3. output directory

---

## 4. Methodological Framework

### 4.1 Hybrid AI Reference Detection

The detection pipeline integrates three complementary mechanisms:

1. **Pattern-based detection**

   * 80+ curated regular expressions for AI-related terminology
   * high precision for explicit disclosures

2. **Semantic similarity analysis**

   * SentenceTransformer embeddings (`all-MiniLM-L6-v2`)
   * cosine similarity against canonical AI implementation descriptions

3. **Contextual validation and filtering**

   * false-positive suppression rules
   * disambiguation of short or overloaded terms (e.g., “AI”, “ML”)

This hybrid approach balances **precision**, **recall**, and **interpretability**, which is critical for academic evaluation.

---

### 4.2 Semantic Thresholds

Two similarity thresholds are applied:

| Threshold | Usage                                      |
| --------- | ------------------------------------------ |
| 0.60      | Standard detection with contextual support |
| 0.68      | Strict semantic-only detection             |

Only references exceeding validated thresholds contribute to the AI Adoption Index.

---

## 5. AI Adoption Index

The AI Adoption Index is a composite indicator computed from **seven weighted dimensions**:

| Dimension            | Weight | Description                           |
| -------------------- | ------ | ------------------------------------- |
| Intensity            | 0.20   | Reference density per document        |
| Semantic relevance   | 0.15   | Mean semantic confidence              |
| Diversity            | 0.15   | Breadth of AI categories              |
| Sentiment            | 0.10   | Tone of AI-related disclosures        |
| Maturity             | 0.15   | Stage of implementation               |
| Future orientation   | 0.10   | Forward-looking commitments           |
| Strategic commitment | 0.15   | Investment and organizational signals |

The index enables **cross-sectional** and **longitudinal** analysis across firms and industries.

---

## 6. Outputs

The system produces multiple research-grade outputs:

* **Excel datasets**

  * raw AI references
  * deduplicated references
  * AI Adoption Index rankings

* **SQLite database**

  * full traceability of extracted references
  * document-level metadata

* **Interactive visualizations**

  * trend analysis
  * radar plots
  * industry comparisons

All outputs are suitable for statistical post-processing and replication.

---

## 7. Reproducibility and Transparency

* deterministic processing pipeline
* configurable thresholds and weights
* explicit false-positive handling
* no black-box scoring mechanisms

The system is designed to support **methodological transparency** and **peer review**.

---

## 8. Citation

If you use this software in academic work, please cite the **English academic version** as follows:

### Text citation

> Galani, S. (2026). *AI Semantic Analyzer v6.1.1 (academic English version)*.
> GitHub repository, branch `english-academic`.
> [https://github.com/SerbanGalani/AI-Semantic-Analyzer](https://github.com/SerbanGalani/AI-Semantic-Analyzer)

### BibTeX

```bibtex
@software{Galani2026AISemanticAnalyzer,
  author = {Serban Galani},
  title = {AI Semantic Analyzer v6.1.1 (Academic English Version)},
  year = {2026},
  url = {https://github.com/SerbanGalani/AI-Semantic-Analyzer},
  note = {GitHub repository, branch: english-academic}
}
```

---

## 9. License

This software is intended for **academic research purposes**.
For commercial usage, please contact the author.

---

## 10. Contact

For research collaboration or methodological questions, please open an issue on this repository.

---

