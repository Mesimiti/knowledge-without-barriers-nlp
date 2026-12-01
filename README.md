# Knowledge Without Barriers (KWB) — Explainable Bilingual NLP Pipeline

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![Gradio UI](https://img.shields.io/badge/UI-Gradio%206.32-orange.svg)](https://www.gradio.app/)
[![MLflow](https://img.shields.io/badge/Tracking-MLflow-0194E2.svg)](https://mlflow.org/)
[![Course](https://img.shields.io/badge/ECL%20545-Natural%20Language%20Processing-green.svg)](#)

An explainable, bilingual (**English–Hindi**) educational retrieval and alignment system designed to prevent ungrounded or hallucinated translations in EdTech and accessibility workflows. Built as the core NLP module for **Knowledge Without Barriers** (VNIT Nagpur M.Tech coursework & Major Project foundation).

---

## 🎯 Motivation & Core Design

Standard translation and dense retrieval systems always return a Top-1 candidate—even when a query falls outside the training distribution or semantic similarity is weak. In educational contexts (such as bilingual learning tools for visually impaired students), presenting a confident-sounding but irrelevant answer causes pedagogical harm.

**Knowledge Without Barriers** addresses this through:
1. **Transparent Linear & Spectral Alignment:** Maps sparse lexical representations (`TF-IDF`) into a compact latent space (`TruncatedSVD`, $d=64$) and aligns English-to-Hindi representations via closed-form L2-regularized **Ridge Regression**.
2. **Confidence-Gated Abstention:** Enforces an explicit cosine-similarity threshold ($\tau = 0.82$) and softmax-entropy uncertainty proxy to withhold low-confidence outputs (`ABSTAINED`) rather than surfacing out-of-domain noise.
3. **Full Auditability & Explainable UI:** Pairs reproducible `MLflow` experiment tracking and automated `pytest` checks with an interactive **Gradio** diagnostic studio (`app_ui.py`).

---

## 🏗️ System Architecture & Matrix Flow

```mermaid
flowchart LR
    A[English Query q] --> B["TF-IDF Layer<br/>(sublinear_tf, V ≤ 15k)<br/>x_en ∈ ℝ^(1 × V)"]
    B --> C["Truncated SVD<br/>(Spectral Compression)<br/>z_en ∈ ℝ^(1 × 64)"]
    C --> D["Ridge Aligner<br/>(W_ridge ∈ ℝ^(64 × 64))<br/>ẑ_hi = z_en · W_ridge"]
    D --> E["L2 Norm & Dot Product<br/>s = Z̃_hi · z̃_hiᵀ ∈ [-1, 1]^N"]
    E --> F{"Confidence Gate<br/>max(s) ≥ τ (0.82)?"}
    F -- Yes --> G["✅ ANSWERED<br/>Top-K Hindi Match + Margin"]
    F -- No --> H["🛑 ABSTAINED<br/>Safe Fallback + Gap Diagnostics"]
```

### Mathematical Formulation
* **Spectral Projection:** $Z_{\text{en}} = X_{\text{en}} V_{\text{en}, :d} \in \mathbb{R}^{N \times 64}$
* **Closed-Form Ridge Alignment ($\alpha = 1.0$):** $W_{\text{ridge}} = (Z_{\text{en}}^\top Z_{\text{en}} + \alpha I_{64})^{-1} Z_{\text{en}}^\top Z_{\text{hi}}$
* **Vectorized Cosine Retrieval:** $\tilde{u} = \frac{u}{\|u\|_2 + \epsilon}, \quad s = \tilde{Z}_{\text{hi}} \tilde{z}_{\text{hi}}^\top \in [-1, 1]^N$

---

## 📊 Experimental Results & Scaling Behavior

Evaluated on audited subsets of the **IIT Bombay English–Hindi Parallel Corpus (`cfilt/iitb-english-hindi`)** at $\tau = 0.82$, $d = 64$, and $\alpha = 1.0$:

| Metric | Run 1: 20,000 Train Rows (200 Val) | Run 2: 100,000 Train Rows (300 Val) | Key Takeaway |
| :--- | :---: | :---: | :--- |
| **Mean Top-1 Cosine Similarity** | `0.7978` | **`0.8551`** | `+0.0573` denser latent neighborhood coverage |
| **Mean Entropy Proxy** | `0.1068` | **`0.0754`** | `-29.4%` lower dispersion across top candidates |
| **Abstention Rate ($\text{sim} < 0.82$)** | `68.00%` (`0.6800`) | **`9.33%` (`0.0933`)** | Higher candidate density lifts valid queries above $\tau$ |
| **Answered Rate ($\text{sim} \ge 0.82$)** | `32.00%` (`0.3200`) | **`90.67%` (`0.9067`)** | Substantial coverage gain without relaxing $\tau$ |

### Live UI Abstention Case Study (`app_ui.py`)
When querying an out-of-domain STEM prompt (*"Photosynthesis and energy conversion in plants"*) against $n = 29,994$ general IITB rows:
* **Top-1 Cosine Similarity:** `0.7674` (vs. threshold $\tau = 0.8200$, **Gap:** `-0.0526`)
* **Decision:** `ABSTAINED` — prevented an unrelated software UI string from being returned as an educational translation.

---

## 📂 Repository Structure

```text
knowledge-without-barriers-nlp/
├── app_ui.py               # Interactive Gradio studio with presets, threshold slider & Top-K diagnostics
├── train_bilingual.py      # TF-IDF + TruncatedSVD + Ridge training, cosine gating & MLflow logging
├── kwb_pipeline.py         # Layer shape/MAC verification, prerequisite DAG checks & entropy gating
├── test_pipeline.py        # Automated pytest unit tests for structural math and abstention logic
├── data/
│   └── data_eda.py         # Cleaning, ratio filtering, deduplication & audit report generator
├── requirements.txt        # Python dependencies
└── .gitignore              # Excludes raw/cleaned CSVs, MLflow DBs, and local caches
```

---

## 🚀 Quickstart

### 1. Environment Setup
```bash
git clone https://github.com/Mesimiti/knowledge-without-barriers-nlp.git
cd knowledge-without-barriers-nlp
python -m pip install -r requirements.txt
```

### 2. Run Unit Tests & Structural Pipeline
```bash
pytest -v
python kwb_pipeline.py
```

### 3. Prepare Data & Train Bilingual Aligner (Optional — requires dataset download)
```bash
python data/data_eda.py
python train_bilingual.py --max-rows 20000 --eval-limit 200 --abstention-threshold 0.82
```

### 4. Launch Interactive Gradio Studio
```bash
python app_ui.py --max-rows 30000 --default-threshold 0.82
```
Open `http://127.0.0.1:7860` in your browser to test English queries, adjust the abstention threshold slider in real time, and inspect Top-K candidate scores.

---

## 🔗 Project Ecosystem & Roadmap

* **MLOps & Deployment Companion:** [`docker_demo_mlops`](https://github.com/Mesimiti/docker_demo_mlops) — Containerized ML deployment workflows exploring reproducible packaging and cloud readiness.
* **Next Steps (M.Tech Major Project):**
  * Adaptive thresholding conditioned on query length, OOV rate, and Top-1/Top-2 margin.
  * Semantic evaluation metrics (`chrF++`, token F1, multilingual embedding cosine) alongside exact match.
  * Domain grounding with curated **NCERT Grades 9–12** bilingual concept graphs and cloud deployment.

---

**Author:** Smriti Singh (`MT24AAC035`) — M.Tech, VNIT Nagpur