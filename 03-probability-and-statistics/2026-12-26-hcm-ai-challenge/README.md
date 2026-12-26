# HCM AI Challenge — Interactive Video Retrieval & Multimodal Indexing

[Back to Module 03](../README.md) · [Back to the master roadmap](../../README.md)

**Session date:** 2026-12-26 · **Module:** 03 — Probability & Mathematical Statistics for Data Science  
**Format:** Textbook-grade study guide covering interactive video retrieval systems inspired by the Video Browser Showdown (VBS), dual-encoder contrastive learning (CLIP), and a production-style multimodal video indexing and search pipeline combining shot boundary detection, OCR, object detection, ASR, place recognition, and FAISS vector search—paired with an executable simulation notebook.

---

## Overview

Finding a specific 5-second moment inside hundreds of hours of unscripted video is a core challenge in applied computer vision and information retrieval. Unlike keyword search over structured documents, raw video streams carry dense visual, textual, spatial, and acoustic signals that must be segmented, indexed, and queried interactively under tight time constraints.

This session introduces the system architecture used in competitive interactive video retrieval challenges (such as the **HCM AI Challenge** and the international **Video Browser Showdown (VBS)**):

1. **Interactive Video Retrieval & VBS Tools:** How human-in-the-loop search interfaces (such as ITEC, NII-UIT, VIRET, HTW, and **vitrivr**) combine caption queries, color/sketch canvases, semantic concept filters, and temporal browsing.
2. **Contrastive Language–Image Pre-training (CLIP):** How dual-encoder architectures align image and text embeddings in a shared unit hypersphere using symmetric contrastive cross-entropy, enabling zero-shot frame retrieval from natural-language descriptions.
3. **End-to-End Indexing & Retrieval Pipeline:** How **TransNet** shot segmentation, **OCR**, **object detection**, **ASR**, **place recognition**, **SQL/JSON** metadata stores, and **FAISS** vector indices (`CLIP` + `BERT` features) work together to rank top-$K$ candidate keyframes via cosine similarity.

---

## Learning outcomes

By the end of this session, you should be able to:

- Explain the **Known-Item Search (KIS)** and **Ad-hoc Video Search (AVS)** workflows popularized by the **Video Browser Showdown (VBS)** and describe how tools like **vitrivr** support multimodal query refinement.
- Formulate **CLIP contrastive pre-training** mathematically using $L_2$-normalized embeddings, temperature-scaled cosine similarity logits, and symmetric InfoNCE loss.
- Perform **zero-shot prediction** and **text-to-frame retrieval** by projecting label prompts or free-form user queries into a shared embedding space.
- Architect a complete **offline indexing and online retrieval pipeline** integrating shot segmentation (TransNet), multimodal extractors (OCR, object detection, ASR, place recognition), structured metadata (SQL/JSON), and dense vector search (FAISS).
- Evaluate retrieval rankings using **Recall@K**, **Mean Reciprocal Rank (MRR)**, and hybrid score fusion combining dense embeddings with metadata constraints.

---

## Session Map

```mermaid
flowchart LR
    VBS["1. VBS & Interactive UI\n(vitrivr / Multimodal Queries)"] --> CLIP["2. CLIP Dual-Encoder\n(Contrastive Pre-training & Zero-Shot)"]
    CLIP --> IDX["3. Offline Video Indexing\n(TransNet + OCR/Det/ASR/Place -> SQL & FAISS)"]
    IDX --> RET["4. Online Retrieval\n(Text Query -> Cosine Top-K Ranking)"]
```

| Artifact | Focus | Key Implementations |
| :--- | :--- | :--- |
| [01 · CLIP & Multimodal Video Retrieval](notebooks/01_clip_and_multimodal_video_retrieval.ipynb) | Contrastive loss & hybrid search | Pure NumPy InfoNCE contrastive loss, zero-shot prompt matching, FAISS-style top-$K$ cosine retrieval, and hybrid visual + OCR/ASR reranking with Recall@K and MRR evaluation |

---

## 1. Interactive Video Retrieval & VBS Tools

The **Video Browser Showdown (VBS)** is an annual live evaluation benchmark where research teams compete to locate target video clips in real time from large shared collections. Across the evolution of VBS systems—including **ITEC** (2012), **NII-UIT** (2013), **VIRET** (2014–2015, 2018), **HTW** (2016), and **vitrivr** (2017, 2019)—modern interactive retrieval interfaces share four design pillars:

1. **Multi-channel query input:** Users can search by free-form text captions, on-screen text (OCR), spoken transcript keywords (ASR), metadata tags, semantic object categories (e.g., `Grass`, `Person`, `Airplane`), or dominant color histograms.
2. **Spatial sketch & concept canvas:** Systems such as **vitrivr** let analysts paint coarse color regions on a 2D canvas and attach object concepts to express spatial layout when wording is ambiguous.
3. **Interactive query refinement:** Analysts dynamically re-weight modalities (for example, adjusting captioning vs. tag weights, toggling color filters such as black-and-white vs. RGB, and tuning similarity thresholds).
4. **Temporal context inspection:** Hovering or clicking any retrieved keyframe opens the surrounding video segment with timeline scrubbing so humans can verify temporal ordering and adjacent shots in seconds.

---

## 2. Contrastive Language–Image Pre-training (CLIP)

Traditional image classifiers learn a fixed set of discrete categories (e.g., 1,000 ImageNet classes). **CLIP** instead learns a joint embedding space from raw $(I_i, T_i)$ image–caption pairs, allowing arbitrary natural-language queries at inference time.

### 2.1 Contrastive Pre-training (Symmetric InfoNCE)

Given a batch of $N$ paired images and captions:

1. An **Image Encoder** produces $L_2$-normalized feature vectors $\mathbf{u}_1, \dots, \mathbf{u}_N \in \mathbb{R}^d$ ($\|\mathbf{u}_i\|_2 = 1$).
2. A **Text Encoder** produces $L_2$-normalized feature vectors $\mathbf{v}_1, \dots, \mathbf{v}_N \in \mathbb{R}^d$ ($\|\mathbf{v}_j\|_2 = 1$).
3. Pairwise scaled cosine similarities form an $N \times N$ logit matrix $S$:

$$
S_{ij} = \frac{\mathbf{u}_i^\top \mathbf{v}_j}{\tau} = \frac{\cos(\mathbf{u}_i, \mathbf{v}_j)}{\tau},
$$

where $\tau > 0$ is a learnable temperature parameter.

4. A **symmetric cross-entropy loss** pushes matched pairs $(i, i)$ on the diagonal toward $1$ and mismatched pairs $(i, j)$ ($i \neq j$) apart:

$$
\mathcal{L}_{\mathrm{CLIP}} = \frac{1}{2}\left(
-\frac{1}{N}\sum_{i=1}^{N}\log\frac{\exp(S_{ii})}{\sum_{j=1}^{N}\exp(S_{ij})}
-\frac{1}{N}\sum_{j=1}^{N}\log\frac{\exp(S_{jj})}{\sum_{i=1}^{N}\exp(S_{ij})}
\right).
$$

### 2.2 Zero-Shot Prediction & Text-to-Frame Search

At test time, a classifier over $K$ candidate labels $\{c_1, \dots, c_K\}$ is constructed on the fly:

1. Wrap each class label into a prompt template such as `"A photo of a {object}."` and encode it into $\mathbf{v}_k$.
2. Encode the query image into $\mathbf{u}$.
3. Select the highest-similarity prompt:

$$
\hat{y} = \arg\max_{k \in \{1,\dots,K\}} \mathbf{u}^\top \mathbf{v}_k.
$$

For **video retrieval**, the roles simply reverse: a user text query $\mathbf{q}$ is encoded once, and cosine similarity $\mathbf{q}^\top \mathbf{u}_m$ is evaluated across all $M$ indexed keyframes.

---

## 3. End-to-End Video Indexing & Retrieval Architecture

```mermaid
flowchart TB
    subgraph Indexing["Offline Indexing Pipeline"]
        V["Raw Video Archive"] --> T["TransNet Shot Segmentation"]
        T --> KF["Representative Keyframes"]
        KF --> OCR["OCR\n(On-screen text, stopword removal, counts)"]
        KF --> DET["Object Detection\n(Class labels & object counts per frame)"]
        KF --> ASR["ASR (Audio)\n(Speech transcript, word counts)"]
        KF --> PLC["Place Recognition\n(Scene / environment class)"]
        OCR & DET & ASR & PLC --> DB[("SQL / JSON Metadata Store")]
        KF --> EMB["CLIP Visual + BERT Text Features"]
        EMB --> FAISS[("FAISS Vector Index (.bin)")]
    end

    subgraph Retrieving["Online Retrieval Pipeline"]
        U["User"] --> UI["Interactive Search Interface"]
        UI --> Q["Text Query"]
        Q --> QEMB["Text CLIP Embedding"]
        QEMB --> SIM["Cosine Similarity Search"]
        FAISS --> SIM
        SIM --> TOP["Top-K Indices (e.g., Top 200)"]
        DB -.-> UI
        TOP --> UI
    end
```

### 3.1 Offline Indexing Stages

1. **Shot Boundary Detection (TransNet):** Video frames change smoothly within a camera shot and jump sharply at cuts or dissolves. **TransNet** detects shot boundaries so the indexer stores representative keyframes instead of redundant 30-FPS duplicates, cutting storage and search latency by $10\times$–$50\times$.
2. **Multimodal Feature Extractors:**
   - **OCR:** Extracts street signs, news chyrons, slide headers, and license plates; removes stopwords and builds inverted word-frequency indices.
   - **Object Detection:** Identifies semantic entities (people, vehicles, animals) and records per-frame object counts (enabling structured queries like `"frame with 3 bicycles"`).
   - **ASR (Automatic Speech Recognition):** Transcribes spoken narration and dialogue per shot for keyword and topic matching.
   - **Place Recognition:** Tags scene categories (e.g., kitchen, highway, stadium) to narrow broad visual queries.
3. **Hybrid Storage (SQL/JSON + FAISS):**
   - Structured counts, timestamps, and transcripts live in **SQL/JSON** tables for exact boolean filtering.
   - Dense **CLIP** (visual-semantic) and **BERT** (textual-semantic) vectors are stored in a **FAISS** binary index for millisecond-scale cosine similarity lookup.

### 3.2 Online Retrieval & Reranking

1. **Dense Candidate Generation:** Encode the user query into a normalized **Text CLIP** vector and retrieve the **top 200** nearest keyframes from **FAISS** via inner product (equivalent to cosine similarity on unit vectors).
2. **Metadata Filtering & Fusion:** Intersect or re-score the top candidates against SQL/JSON predicates (e.g., required OCR token, object count, or ASR keyword):

$$
\mathrm{score}(q, f) = w_{\mathrm{clip}}\,\cos(\mathbf{q}_{\mathrm{clip}}, \mathbf{u}_f) + w_{\mathrm{bert}}\,\cos(\mathbf{q}_{\mathrm{bert}}, \mathbf{b}_f) + w_{\mathrm{meta}}\,\mathrm{match}_{\mathrm{meta}}(q, f).
$$

3. **Human-in-the-Loop Inspection:** Present the ranked grid in the interactive UI so the user can inspect adjacent frames in the same shot or refine the query.

---

## 4. Evaluation Metrics for Retrieval

| Metric | Formula | Interpretation |
| :--- | :--- | :--- |
| **Recall@K** | $\frac{\text{Relevant items in top } K}{\text{Total relevant items}}$ | Fraction of target shots surfaced within the top-$K$ results (critical when an analyst scans a grid of $K=200$ thumbnails). |
| **Precision@K** | $\frac{\text{Relevant items in top } K}{K}$ | Proportion of the top-$K$ thumbnails that actually match the query. |
| **Mean Reciprocal Rank (MRR)** | $\frac{1}{|Q|}\sum_{i=1}^{|Q|}\frac{1}{\mathrm{rank}_i}$ | Rewards placing the first correct frame as close to rank $1$ as possible. |

---

## 5. Summary & References

- **Multimodal retrieval outperforms single signals:** Dense CLIP embeddings capture global visual semantics and composition, while OCR, ASR, object counts, and place tags resolve fine-grained text, speech, and cardinality constraints.
- **References:**
  - Radford, A. et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision (CLIP)*. ICML.
  - Souček, T. & Lokoč, J. (2020). *TransNet V2: An effective deep network architecture for fast shot transition detection*.
  - Rossetto, L. et al. *vitrivr: Interactive Multimedia Retrieval*: <https://vitrivr.org/>
  - Video Browser Showdown (VBS): <https://videobrowsershowdown.org/>
  - Johnson, J., Douze, M., & Jégou, H. *FAISS: A Library for Efficient Similarity Search*: <https://github.com/facebookresearch/faiss>
