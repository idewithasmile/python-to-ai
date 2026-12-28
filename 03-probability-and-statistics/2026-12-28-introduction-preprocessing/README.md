# Introduction & Text Preprocessing (NLP Foundations)

[Back to Module 03](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-12-28 · **Module:** 03 — Probability & Mathematical Statistics for Data Science  
**Format:** Textbook-grade study guide introducing Natural Language Processing (NLP)—covering linguistic challenges, task taxonomy, the end-to-end NLP & MLOps pipeline, text representation, core sequence tasks (language modeling, POS tagging, parsing), and HTML web scraping with `requests` and `BeautifulSoup`—paired with an executable text-collection and preprocessing notebook.

---

## Overview

Most real-world human knowledge lives in **unstructured text**—news articles, financial reports, medical records, customer reviews, and web pages—rather than neat relational tables. Natural Language Processing (NLP) sits at the intersection of **Linguistics**, **Computer Science**, and **Artificial Intelligence** to turn raw text into structured representations suitable for analysis, search, and prediction.

This session surveys the complete NLP engineering workflow from raw web collection to production serving:

1. **Foundations & Linguistic Challenges:** Why ASR, NLU (morphology, syntax, semantics, pragmatics, phonology), and NLG are hard due to lexical/syntactic ambiguity, slang, idioms, and surface variations.
2. **Task Taxonomy & Hierarchy:** Mapping tasks from spell checking and keyword search up to summarization, translation, and open-domain dialogue across the hierarchy of language blocks.
3. **End-to-End NLP Pipeline:** Text collection, normalization/preprocessing, Exploratory Data Analysis (EDA), sparse vs. dense vector representations, neural architectures (MLP, CNN, RNN/LSTM/GRU), and containerized HTTP/JSON serving.
4. **Core NLP Track & Web Text Collection:** Previewing statistical language models, POS tagging, constituency/dependency parsing, and building a two-stage `requests` + `BeautifulSoup` HTML scraper.

---

## Learning outcomes

By the end of this session, you should be able to:

- Define **NLP**, distinguish **ASR**, **NLU**, and **NLG**, and identify core linguistic failure modes (ambiguity, non-standard text, idioms, and phrasing variations).
- Rank common NLP tasks by relative difficulty and connect them to the linguistic hierarchy from phonemes and morphemes up to syntax and discourse context.
- Design a complete **text preprocessing pipeline** (HTML/URL removal, lowercasing, punctuation/stopword/rare-word handling, emoji normalization, tokenization, stemming, and lemmatization).
- Contrast **one-hot (sparse)** encodings with **dense distributed embeddings** and describe how text features combine with numerical and categorical tabular features.
- Implement a two-stage web scraper using `requests`, `urllib.parse.urljoin`, and `BeautifulSoup` to extract article links and body paragraphs cleanly from HTML pages.

---

## Session Map

```mermaid
flowchart LR
    C["1. Text Collection\n(Web Scraping / APIs)"] --> P["2. Preprocessing\n(Clean, Tokenize, Normalize)"]
    P --> E["3. EDA & Features\n(Balance, Freq, Embeddings)"]
    E --> M["4. Modeling\n(MLP, CNN, RNN, Transformer)"]
    M --> D["5. Evaluation & Serving\n(SavedModel, Container, HTTP JSON)"]
```

| Artifact | Focus | Key Implementations |
| :--- | :--- | :--- |
| [01 · Text Collection & Preprocessing](notebooks/01_text_collection_and_preprocessing.ipynb) | Web scraping & text cleaning | Two-stage `requests` + `BeautifulSoup` link/article extractor, offline HTML DOM extraction demo, and an end-to-end preprocessing + token frequency EDA pipeline |

---

## 1. What Is NLP & Why Is Language Hard?

NLP enables computers to analyze, understand, and generate human language across three tightly coupled sub-areas:

- **Automatic Speech Recognition (ASR):** Converting acoustic speech waveforms into discrete text transcripts.
- **Natural Language Understanding (NLU):** Extracting structured meaning across five linguistic layers:
  - *Phonology* (sound patterns)
  - *Morphology* (word formation, prefixes, suffixes, roots)
  - *Syntax* (grammatical phrase structure)
  - *Semantics* (literal meaning of words and compositions)
  - *Pragmatics* (intent and context-dependent interpretation)
- **Natural Language Generation (NLG):** Producing fluent, coherent natural-language responses from structured data or latent representations.

### Core Linguistic Challenges

| Challenge | Example | Why Naive Rules Fail |
| :--- | :--- | :--- |
| **Ambiguity** | *"The horse kicks the stone horse"* (`"Con ngựa đá con ngựa đá"`) | Identical tokens can act as noun, verb, or modifier depending on syntactic attachment |
| **Non-standard language** | Slang, phonetic spelling, abbreviations, typos | Out-of-vocabulary tokens break rigid dictionary lookups |
| **Idioms** | Figurative expressions whose meaning is non-compositional | Word-by-word translation or summation misses the true intent |
| **Surface variations** | Synonyms and euphemisms expressing the same event | Exact string matching fails when phrasing changes |

---

## 2. NLP Tasks, Applications & Difficulty Spectrum

### Language Hierarchy & Associated Tasks

1. **Phonemes & Words** $\rightarrow$ Speech-to-Text, Speaker Identification, Text-to-Speech.
2. **Morphemes, Lexemes & Phrases** $\rightarrow$ Tokenization, Lemmatization, POS Tagging, Named Entity Recognition.
3. **Syntax & Sentences** $\rightarrow$ Constituency & Dependency Parsing, Relation Extraction.
4. **Context & Discourse** $\rightarrow$ Summarization, Topic Modeling, Sentiment Analysis, Question Answering.

### Difficulty Progression (Easier $\rightarrow$ Harder)

Spell Checking $\rightarrow$ Keyword-Based Information Retrieval $\rightarrow$ Topic Modeling $\rightarrow$ Information Extraction $\rightarrow$ Text Classification $\rightarrow$ Closed-Domain Conversational Agent $\rightarrow$ Text Summarization $\rightarrow$ Question Answering $\rightarrow$ Machine Translation $\rightarrow$ Open-Domain Conversational Agent.

**Industry applications** span spam filtering, search engines, virtual assistants (`ASR -> NLU -> NLG`), financial news sentiment for market forecasting, and extracting structured clinical variables from Electronic Medical Records (EMR).

---

## 3. End-to-End NLP Pipeline

### 3.1 Text Collection & Preprocessing

Text is gathered from news portals, government filings, social media, RSS feeds, pricing pages, and research corpora using HTTP clients (`requests`), HTML parsers (`BeautifulSoup`), or browser automation (`Selenium` for JavaScript-rendered pages).

Standard cleaning operations before modeling include:
- Stripping HTML tags, URLs, and boilerplate headers.
- Lowercasing and contraction standardization.
- Removing or normalizing punctuation, numbers, emojis, and emoticons.
- Removing stopwords (high-frequency functional words) and ultra-rare tokens, plus optional spelling correction.
- **Tokenization** (sentence and word splitting) followed by **stemming** (rule-based suffix stripping) or **lemmatization** (dictionary-aware base forms).

### 3.2 Exploratory Data Analysis (EDA) & Representations

- Inspect **class balance** (balanced vs. imbalanced labels) and **token frequency distributions** (typically following a heavy-tailed Zipf curve).
- **Basic vs. Advanced Representations:**
  - *One-hot vectors:* Sparse vectors of length $|V|$ with a single `1` per word (no notion of semantic similarity: $\mathbf{v}_{\text{Rome}}^\top \mathbf{v}_{\text{Paris}} = 0$).
  - *Dense embeddings:* Low-dimensional continuous vectors ($\mathbb{R}^d$) where semantically related words (`man`/`woman`, `king`/`queen`) occupy structured geometric subspaces.
- **Multimodal Tabular + Text Fusion:** Combine Transformer text embeddings with scaled numerical features and encoded categorical features inside a unified prediction head.

### 3.3 Modeling & Production Deployment

- **Architectures:** Feedforward MLPs over pooled features, 1D CNNs with multi-width filters and max-over-time pooling, recurrent networks (**RNN / LSTM / GRU**), and **Transformers**.
- **Deployment Workflow:** Package trained `SavedModel` / ONNX weights inside containers, expose HTTP POST endpoints accepting and returning JSON payloads, track experiments (MLflow / Weights & Biases), version datasets (DVC), and monitor drift in production.

---

## 4. Core NLP Foundations Roadmap

| Topic | Core Question | Key Representation / Output |
| :--- | :--- | :--- |
| **1. Preprocessing & Tokenization** | How do we clean and segment raw text? | Clean token sequences and sentence boundaries |
| **2. Statistical Language Models** | How likely is a word given prior context? | $P(w_t \mid w_{t-n+1}, \dots, w_{t-1})$ via n-grams or neural context projections |
| **3. Part-of-Speech (POS) Tagging** | What grammatical role does each token play? | Sequence tags (`CC`, `CD`, `DT`, `IN`, `JJ`, `NN`, `VBZ`, `PRP`, ...) |
| **4. Constituency & Dependency Parsing** | How do tokens group and modify one another? | Phrase-structure trees (`S -> NP VP`) and directed dependency arcs (`nsubj`, `obj`, `root`) |

---

## 5. Web Text Collection Pattern (`requests` + `BeautifulSoup`)

A clean news crawler separates **link discovery** from **article extraction**:

1. **Fetch & parse listing page:** Request HTML with a `User-Agent` header and a network timeout, parse via `BeautifulSoup(resp.text, "html.parser")`, find article containers, and resolve relative `href` links to absolute URLs with `urllib.parse.urljoin(base_url, href)`.
2. **Fetch & parse article body:** Locate the main content container (`div`, `article`), collect `<p>` elements, extract normalized text via `.stripped_strings`, and join paragraphs cleanly.

---

## 6. Summary & References

- **Clean data drives downstream accuracy:** Thoughtful scraping, encoding hygiene, tokenization, and EDA catch label imbalance and HTML noise long before model training begins.
- **References:**
  - Jurafsky, D. & Martin, J. H. *Speech and Language Processing* (3rd ed. draft): <https://web.stanford.edu/~jurafsky/slp3/>
  - BeautifulSoup 4 Documentation: <https://www.crummy.com/software/BeautifulSoup/bs4/doc/>
  - Requests HTTP Library: <https://requests.readthedocs.io/>
