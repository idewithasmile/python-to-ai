# Text Project: Text Retrieval (Using Pretrained Embeddings)

[Back to Module 02](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-12-17 · **Module:** 02 — Mathematics for Machine Learning (Calculus & Linear Algebra)  
**Format:** Textbook-grade study guide covering the ad-hoc Text Retrieval pipeline, lexical representations (Bag-of-Words, Document-Term Matrix, TF-IDF), text normalization (lowercasing, punctuation/stopword removal, stemming), cosine-similarity ranking, and dense semantic search with pretrained Transformer/BERT embeddings, paired with an executable end-to-end retrieval notebook.

---

## Overview

**Text Retrieval (TR)**—a core branch of **Information Retrieval (IR)**—matches a user's ad-hoc search query against a corpus of documents and returns a ranked list ordered by relevance. Modern search engines, FAQ assistants, and Retrieval-Augmented Generation (RAG) pipelines all rest on the same conceptual workflow: normalize text, map documents and queries into a shared mathematical vector space, index them, compute similarity scores, and rank the top candidates.

This session develops two complementary retrieval paradigms side by side:

1. **Sparse Lexical Retrieval (Vector Space Model):** Text normalization → vocabulary & Bag-of-Words / TF-IDF Document-Term Matrix → cosine similarity ranking. Fast, transparent, and exact on keyword matches, yet brittle when query and document use different phrasing (synonyms).
2. **Dense Semantic Retrieval (Pretrained Embeddings):** Mapping text into low-dimensional contextual vectors (e.g., 384-dimensional Sentence-BERT embeddings) → cosine similarity ranking. Captures meaning, paraphrasing, and cross-term relatedness beyond exact token overlap.

---

## Learning outcomes

By the end of this session, you should be able to:

- Diagram the end-to-end **ad-hoc Text Retrieval pipeline** (`Corpus` → `Preprocessing` → `Vectorization & Indexing` → `Query Processing` → `Similarity & Ranking`).
- Explain linguistic challenges in text representation (synonymy, antonymy, polysemy, relatedness, connotation) and categorize representations into context-independent sparse/static vs. context-dependent neural embeddings.
- Implement **text normalization** (lowercasing, punctuation removal, stopword filtering, and stemming) and explain how it reduces vocabulary size and sparsity.
- Construct a **Bag-of-Words** (binary and count) and **TF-IDF** **Document-Term Matrix**, and justify why **cosine similarity** is preferred over raw dot product for variable-length documents.
- Outline the **semantic search** architecture using pretrained bidirectional Transformer encoders (BERT / Sentence Transformers) and compare lexical vs. dense retrieval trade-offs.

---

## Session Map

```mermaid
flowchart LR
    C["Corpus\n(Document Collection)"] --> N["Text Normalization\n(Lower, Punct, Stopwords, Stem)"]
    Q["User Query"] --> N
    N --> V1["Lexical Vectorizer\n(BoW / TF-IDF Matrix)"]
    N --> V2["Semantic Encoder\n(Pretrained BERT / Dense Embeddings)"]
    V1 --> R["Cosine Similarity\n& Descending Rank"]
    V2 --> R
    R --> O["Top-k Relevant Documents"]
```

| Notebook | Focus | Key Implementations |
| :--- | :--- | :--- |
| [01 · Text Retrieval: TF-IDF & Semantic Embeddings](notebooks/01_text_retrieval_tfidf_and_embeddings.ipynb) | Complete TR pipeline | Text normalizer, from-scratch BoW & binary BoW, Document-Term Matrix, TF-IDF vectorizer, cosine similarity ranker, and optional `sentence-transformers` semantic search interface (with lightweight SVD/LSA dense fallback) |

---

## 1. The Text Retrieval Problem & Pipeline

### 1.1 Core Terminology

| Term | Definition |
| :--- | :--- |
| **Corpus** | Collection of documents $\mathcal{D} = \{d_1, d_2, \dots, d_M\}$ available to search |
| **Query ($q$)** | User-submitted text expressing an **information need** |
| **Terms** | Indexed units extracted from text (usually normalized words or subwords) |
| **Index** | Data structure enabling fast document lookup (e.g., inverted index or Document-Term Matrix) |
| **Relevance** | Degree to which a returned document satisfies the user's information need |

In the project formulation (modeled on **MS MARCO v1.1** entity passages), a user issues a natural-language question such as *"what is the official language in Fiji"* and the retrieval system returns the top-$k$ most relevant passages from the corpus.

### 1.2 Why Text Representation Is Hard

Unlike numeric sensor readings, raw strings cannot be compared directly with Euclidean or angular distances until embedded into a vector space. Key linguistic obstacles include:

- **Synonymy:** Different tokens sharing similar meaning (*water* vs. *H₂O*).
- **Antonymy:** Similar syntactic contexts with opposite meanings (*up* vs. *down*).
- **Polysemy:** Identical spelling with context-dependent meaning (*mouse* the animal vs. computer device; *sentence* in grammar vs. law).
- **Relatedness & Similarity:** Co-occurring or associated concepts (*car*/*trunk*, *coffee*/*cup*).
- **Connotation:** Sentiment polarity beyond literal definition (*great* vs. *terrible*).

### 1.3 Taxonomy of Text Representations

| Paradigm | Learning Required | Context-Dependent? | Representative Methods |
| :--- | :---: | :---: | :--- |
| **Count / Statistical** | No (corpus stats) | No | Bag-of-Words (BoW), Binary BoW, TF-IDF, BM25 |
| **Static Neural Embeddings** | Yes | No | Word2Vec (CBOW, Skip-Gram), GloVe, FastText |
| **Contextual Embeddings** | Yes (deep sequence models) | Yes | ELMo, CoVe, BERT / Sentence-BERT, GPT |

---

## 2. Text Normalization

Without normalization, `"Learning"`, `"learning"`, and `"learning."` become three separate vocabulary entries, inflating dimensionality and hurting recall. A standard lexical normalization pipeline applies:

1. **Optional markup cleanup:** Strip URLs, HTML tags, and extra whitespace.
2. **Lowercasing:** Fold case so `"Python"` and `"python"` map to the same token.
3. **Punctuation removal:** Drop trailing periods, commas, and question marks (`"ai."` → `"ai"`).
4. **Stopword removal:** Filter high-frequency function words (*is, the, a, of, to, this*) that carry little topical signal.
5. **Stemming (e.g., Porter Stemmer):** Reduce inflected word forms (*change, changing, changes, changer* → *chang*) to a common stem to collapse sparsity and shrink the vocabulary.

> [!NOTE]
> **Lexical vs. semantic preprocessing:** Aggressive stopword removal and stemming help BoW and TF-IDF pipelines, but **pretrained Transformer encoders** (such as BERT) expect natural, unstemmed text with punctuation and casing cues intact because their subword tokenizers and self-attention rely on full sentence syntax.

---

## 3. Sparse Vectorization & Indexing

### 3.1 Bag-of-Words (BoW) and Document-Term Matrix

**Bag-of-Words** represents each document by the multiplicity of its vocabulary terms, ignoring grammar and word order:

- **Count BoW:** Entry $(i, j)$ counts how often term $t_j$ appears in document $d_i$.
- **Binary BoW:** Entry $(i, j) \in \{0, 1\}$ records only whether term $t_j$ is present.

Stacking all $M$ document vectors over a vocabulary of size $V$ produces the **Document-Term Matrix** $\mathbf{M} \in \mathbb{R}^{M \times V}$:

| Document | `deep` | `learning` | `book` | `machine` | `algorithm` | `ai` | `from` | `scratch` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *"deep learning book"* | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| *"machine learning algorithm"* | 0 | 1 | 0 | 1 | 1 | 0 | 0 | 0 |
| *"learning ai from scratch"* | 0 | 1 | 0 | 0 | 0 | 1 | 1 | 1 |

In production search engines, sparse Document-Term Matrices are commonly stored as **inverted indexes** mapping each term directly to the list of document IDs containing it (posting lists).

### 3.2 TF-IDF Weighting

Raw term counts over-weight common words that appear in nearly every document. **Term Frequency–Inverse Document Frequency (TF-IDF)** balances local frequency against global rarity:

$$
\mathrm{tf}(t, d) = \frac{\text{count}(t, d)}{\sum_{t' \in d} \text{count}(t', d)}, \qquad
\mathrm{idf}(t, \mathcal{D}) = \log\!\left(\frac{1 + M}{1 + \mathrm{df}(t)}\right) + 1,
$$

$$
\mathrm{tfidf}(t, d, \mathcal{D}) = \mathrm{tf}(t, d) \cdot \mathrm{idf}(t, \mathcal{D}).
$$

---

## 4. Similarity Scoring & Ranking

Given a vectorized query $\mathbf{q} \in \mathbb{R}^d$ and document vector $\mathbf{d} \in \mathbb{R}^d$, the raw dot product $\mathbf{q}^\top \mathbf{d}$ favors **longer documents** with larger vector norms even when they are less topically focused.

**Cosine similarity** removes magnitude bias by measuring only the cosine of the angle $\theta$ between the two vectors:

$$
\mathrm{cosine\_similarity}(\mathbf{q}, \mathbf{d}) = \frac{\mathbf{q} \cdot \mathbf{d}}{\|\mathbf{q}\|_2\,\|\mathbf{d}\|_2} = \frac{\sum_{i=1}^{d} q_i d_i}{\sqrt{\sum_{i=1}^{d} q_i^2}\,\sqrt{\sum_{i=1}^{d} d_i^2}} \in [-1, 1].
$$

For non-negative BoW/TF-IDF vectors, cosine similarity lies in $[0, 1]$ (`1` = identical direction, `0` = orthogonal / no shared terms). The ranking step simply scores every document against $\mathbf{q}$ and sorts descending to return the top-$k$ results.

---

## 5. Semantic Search with Pretrained Embeddings

Lexical methods fail whenever a query uses *paraphrased language* with zero exact word overlap (e.g., *"automobile repair"* vs. *"car maintenance"*).

**BERT (Bidirectional Encoder Representations from Transformers)** processes entire sentences bidirectionally using Transformer encoder layers to produce contextualized token representations. **Sentence Transformers** pool those representations into a single fixed-length dense vector (commonly $d = 384$ for lightweight models such as `all-MiniLM-L6-v2`).

| Dimension | Lexical Retrieval (BoW / TF-IDF) | Dense Semantic Search (Sentence-BERT) |
| :--- | :--- | :--- |
| **Vector shape** | Sparse, high-dimensional ($V \sim 10^4\text{--}10^6$) | Dense, compact ($d = 384\text{--}1024$) |
| **Exact keyword / ID match** | Very strong | Sometimes weaker on rare acronyms/codes |
| **Synonym & paraphrase match** | Weak (vocabulary mismatch) | Strong (semantic similarity) |
| **Compute requirement** | Fast on CPU; minimal memory | Higher indexing cost; benefits from GPU |
| **Best modern practice** | Often paired with dense retrieval in **hybrid search** | Combines lexical precision with semantic recall |

---

## 6. Summary & References

- **End-to-end IR architecture:** Normalize → vectorize → index → compute cosine similarity → sort descending.
- **Cosine over dot product:** Length normalization prevents long documents from dominating ranking scores.
- **Beyond keywords:** Pretrained dense embeddings capture meaning and synonymy using the exact same cosine-similarity ranking stage.
- **References:**
  - Manning, C. D., Raghavan, P., & Schütze, H. *Introduction to Information Retrieval*: <https://nlp.stanford.edu/IR-book/>
  - Devlin, J. et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL.
  - Reimers, N. & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. EMNLP.
  - MS MARCO Dataset: <https://microsoft.github.io/msmarco/>
