<div align="center">

# RAGSmith+: Cost-Aware Metaheuristic Optimization for Modular RAG Pipelines

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C.svg?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![LLM](https://img.shields.io/badge/LLM-Qwen2.5--7B--Instruct-6f42c1.svg?style=flat-square)](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
[![Colab](https://img.shields.io/badge/Open%20in-Google%20Colab-F9AB00.svg?style=flat-square&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/<YOUR_USERNAME>/RAGSmith-Plus/blob/main/notebooks/RAGSmith_Plus_B16.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)

*A reproducible, leakage-free benchmarking framework for joint discrete–continuous hyperparameter optimization of Retrieval-Augmented Generation (RAG) systems under strict evaluation budgets.*

</div>

---

## Overview

Hyperparameter tuning in Retrieval-Augmented Generation (RAG) is computationally expensive because modifying offline indexing parameters (chunk size $C$, overlap $O$) triggers full corpus re-indexing, while online retrieval and generation parameters strongly govern both **answer quality** and **token/latency costs**.

**RAGSmith+** extends standard accuracy-only RAG optimization along four axes:

1. **5-Criteria Cost-Aware Objective:** Jointly optimizes **Faithfulness**, **Span-Level Retrieval**, **Answer Relevance**, **Latency**, and **Token Consumption** using dev-calibrated min–max normalization.
2. **Mixed Discrete–Continuous Search Space:** Tunes 8 interdependent pipeline parameters—spanning chunking, hybrid Dense+BM25 retrieval, Cross-Encoder reranking, U-shaped prompt ordering, similarity thresholding, and sentence-level context compression.
3. **Two-Layer Caching Architecture ($C_{\text{idx}} + C_{\text{eval}}$):** Separates offline index caching from online evaluation caching so inner-loop continuous refinement incurs **zero re-indexing overhead**.
4. **Hybrid & Index-Aware Metaheuristics:** Benchmarks six optimization algorithms—including **Memetic GA-SA**, **RAGSmith GA-PSO**, and **Index-Aware Simulated Annealing (IA-SA)**—under strictly matched evaluation budgets and multi-seed statistical testing.

---

## Modular RAG Architecture & Search Space

| Layer | Parameter | Domain / Type | Role in Pipeline |
| :--- | :---: | :--- | :--- |
| **Offline (Indexing)** | $C$ | $\{128, 256, 384, 512\}$ (Discrete) | Token chunk size (`cl100k_base`) |
| **Offline (Indexing)** | $O$ | $\{0, 32, 64, 128\},\; 0 \le O < C$ (Discrete) | Inter-chunk token overlap |
| **Online (Retrieval)** | $K$ | $\{1, 2, 3, 4, 5\}$ (Discrete) | Number of retrieved passages passed to LLM |
| **Online (Retrieval)** | $R$ | $\{0, 1\}$ (Binary) | Cross-Encoder reranking (`ms-marco-MiniLM-L-6-v2`) |
| **Online (Retrieval)** | $\alpha$ | $[0.0, 1.0]$ (Continuous) | Hybrid score weight ($\alpha \cdot \text{FAISS} + (1-\alpha)\cdot \text{BM25}$) |
| **Online (Post-Proc)** | $\tau$ | $[0.0, 0.5]$ (Continuous) | Minimum relevance threshold for passage filtering |
| **Online (Context)** | $P_o$ | $\{\text{desc}, \text{u\_shape}\}$ (Categorical) | Passage ordering to mitigate *Lost-in-the-Middle* |
| **Online (Context)** | $\rho$ | $[0.0, 0.5]$ (Continuous) | Lightweight sentence-level compression ratio |

### 5-Criteria Objective Function (Minimized)

$$\mathcal{L}(x) = 0.30\,(1 - \text{Faithfulness}) + 0.25\,(1 - \text{Retrieval@5}) + 0.25\,(1 - \text{AnswerRel}) + 0.10\,\widehat{\text{Latency}} + 0.10\,\widehat{\text{Tokens}}$$

* **Generator & Judge:** `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4 quantized, deterministic greedy decoding)
* **Dense Retriever:** `BAAI/bge-small-en-v1.5` + `FAISS IndexFlatIP`
* **Sparse Retriever:** `BM25Okapi`
* **Reranker & Compressor:** `cross-encoder/ms-marco-MiniLM-L-6-v2`
* **Leakage-Free Protocol:** Document-level split into `DEV` (calibration), `OPT` (optimization), and unseen `TEST` (final frozen evaluation across 3 random seeds: `42, 100, 2025`).

---

## Main Results (Unseen `TEST` Split, $B_{\max} = 16$)

All metrics are averaged across 3 independent random seeds on 30 unseen test questions. **Lower** is better for `Loss`, `Tokens`, `Latency`, and `Idx Misses`; **higher** is better for `Faithfulness`, `Retrieval`, `Answer Rel`, and `Cache Hit %`.

| Method | TEST Loss ($\downarrow$) | Faithfulness ($\uparrow$) | Retrieval ($\uparrow$) | Answer Rel ($\uparrow$) | Avg Tokens ($\downarrow$) | Latency (s) ($\downarrow$) | $C_{\text{idx}}$ Hit % ($\uparrow$) | $C_{\text{eval}}$ Hit % ($\uparrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive RAG** *(Baseline)* | 0.2931 ± 0.0000 | 0.7333 | **0.9667** | 0.8791 | 839.6 | 4.122 | 0.0% | 0.0% |
| **RAGSmith-GA** *(Accuracy-Only)* | 0.2546 ± 0.0073 | 0.7622 | 0.9639 | 0.9007 | 715.0 | 3.823 | 60.4% | 26.2% |
| **RAGSmith+-GA** | 0.2380 ± 0.0267 | 0.7444 | 0.9523 | 0.8700 | 478.4 | 3.614 | 60.4% | 7.7% |
| **RAGSmith IA-SA** | 0.2398 ± 0.0298 | 0.7445 | 0.9482 | 0.8774 | 496.0 | 3.632 | 75.0% | 15.8% |
| **RAGSmith GA-PSO** | 0.2177 ± 0.0193 | 0.7511 | 0.9472 | 0.8807 | 410.8 | 3.375 | **81.7%** | **26.7%** |
| **Memetic GA-SA** | **0.2103 ± 0.0118** | **0.7755** | 0.9496 | **0.9058** | 439.3 | 3.468 | 71.4% | 19.2% |
| **Random Search** | **0.2089 ± 0.0111** | 0.7489 | 0.9574 | 0.8885 | **375.1** | **3.343** | 33.3% | 0.0% |

### Key Takeaways

* **Highest Generation Quality at Nearly Half the Token Cost:** `Memetic GA-SA` achieves the highest **Faithfulness (`0.7755`)** and **Answer Relevance (`0.9058`)** of all 7 methods while reducing token usage by **47.7%** vs. `Naive RAG` and **38.6%** vs. `RAGSmith-GA`.
* **Statistically Significant Gains:** Friedman omnibus testing across the 30 paired test questions confirms highly significant differences in both 5-criteria loss ($\chi^2 = 77.06,\; p = 1.45 \times 10^{-14}$) and token cost ($\chi^2 = 173.94,\; p = 6.55 \times 10^{-35}$). Pairwise Wilcoxon signed-rank tests (Holm–Bonferroni corrected) verify that `Memetic GA-SA` significantly outperforms:
  * `Naive RAG` (**28–2 wins**, $p_{\text{holm}} = 2.9 \times 10^{-5}$)
  * `RAGSmith-GA` (**24–6 wins**, $p_{\text{holm}} = 0.0030$)
  * `RAGSmith+-GA` (**22–8 wins**, $p_{\text{holm}} = 0.0251$)
  * `RAGSmith IA-SA` (**24–6 wins**, $p_{\text{holm}} = 0.0251$)
* **Index-Aware Scalability:** Under low budgets ($B_{\max}=16$), `Random Search` matches `Memetic GA-SA` on aggregate loss ($p_{\text{holm}} = 0.67$), but sacrifices answer faithfulness (`0.7489` vs. `0.7755`) and suffers from only **33.3% index cache hit rate** (`10.67` full rebuilds) vs. **81.7%** for `RAGSmith GA-PSO` and **75.0%** for `RAGSmith IA-SA` (`4.00` rebuilds—a **62.5%** reduction in indexing overhead).
* **Weight Sensitivity Robustness:** Across 4 user preference profiles, `Memetic GA-SA` ranks **#1 overall** in both *Accuracy-Focused* (`0.1794`) and *Faithfulness-First* (`0.1946`) deployments.

---

## Visual Summary

| Optimization Convergence (`OPT`) | Quality vs. Token Cost Pareto (`TEST`) |
| :---: | :---: |
| ![Convergence](figures/fig1_convergence.png) | ![Pareto](figures/fig2_pareto_quality_cost.png) |

| Unseen `TEST` Performance Breakdown | Cache Efficiency & Corpus Scalability |
| :---: | :---: |
| ![Test Bars](figures/fig3_test_comparison_bars.png) | ![Cache Scalability](figures/fig4_cache_and_scalability.png) |

<details>
<summary><b>Click to view Weight Sensitivity Analysis (Figure 5)</b></summary>
<br>
<p align="center">
  <img src="figures/fig5_weight_sensitivity.png" alt="Weight Sensitivity Analysis" width="85%">
</p>
</details>

---

## Repository Structure

```text
RAGSmith-Plus/
├── notebooks/
│   ├── RAGSmith_Plus_B16.ipynb           # Main benchmark (B_max=16, 3 seeds, full stats & plots)
│   └── RAGSmith_Plus_Medicine_B32.ipynb  # Cross-domain medical benchmark (B_max=32, Warm-Start) [WIP]
├── results/
│   ├── final_paper_table.csv             # Master OPT/TEST + cache efficiency summary
│   ├── statistical_tests.csv             # Pairwise Wilcoxon + Holm-Bonferroni results
│   ├── weight_sensitivity_B16.csv        # Sensitivity across 4 objective weight profiles
│   ├── cache_ablation_B16.csv            # Two-layer cache (C_idx & C_eval) statistics
│   ├── converged_hyperparams_B16.csv     # Mean converged pipeline hyperparameters per method
│   ├── opt_summary.csv                   # Per-seed optimization logs
│   ├── test_summary_per_run.csv          # Per-seed unseen test evaluations
│   └── test_per_question.csv             # Per-question paired test metrics (N=30)
├── figures/
│   ├── fig1_convergence.png
│   ├── fig2_pareto_quality_cost.png
│   ├── fig3_test_comparison_bars.png
│   ├── fig4_cache_and_scalability.png
│   └── fig5_weight_sensitivity.png
└── README.md
