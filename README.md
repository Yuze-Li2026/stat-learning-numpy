# stat-learning-numpy — Pure NumPy Implementations of *Statistical Learning Method* (2nd Ed.)

> **English** · [中文](README.zh-CN.md) · [Interactive Atlas & 59-Plot Gallery (GitHub Pages)](https://yuze-li2026.github.io/stat-learning-numpy/)

[![Online Atlas](https://img.shields.io/badge/Online%20Atlas-59%20Plots%20%C2%B7%20KaTeX-0f766e.svg)](https://yuze-li2026.github.io/stat-learning-numpy/)
[![CI](https://github.com/Yuze-Li2026/stat-learning-numpy/actions/workflows/ci.yml/badge.svg)](https://github.com/Yuze-Li2026/stat-learning-numpy/actions/workflows/ci.yml)
[Code license: MIT](LICENSE) · [Third-party notices](NOTICE.md)

From-scratch, pure-NumPy implementations of **19 core algorithms** from Li Hang's classic textbook *Statistical Learning Method* (2nd Edition, Tsinghua University Press), using **only NumPy and the Python standard library** (no scikit-learn, SciPy, PyTorch, or pandas). Browse all 19 KaTeX derivations, 59 Matplotlib plots from runnable examples (including synthetic fixtures), and source files directly online at https://yuze-li2026.github.io/stat-learning-numpy/.

Every chapter directory includes:
- `model.py`: clean pure-NumPy algorithm implementation (`fit` / `predict` / `transform`)
- `demo.py`: runnable benchmark script with matplotlib visualizations saved under `fig/`
- `model.md`: mathematical formulation, derivation notes, algorithm steps, and experimental results
- Offline-ready datasets (UCI Iris, scikit-image astronaut) and deterministic, original synthetic text and graph fixtures + `unittest` regression suite.

**Start learning:** [study sequence and exercises](STUDY.md). This independent AI-assisted resource is not affiliated with or endorsed by the author or publisher.

## Real Experimental Plot Gallery

Every chapter ships with real matplotlib plots under `fig/` (59 figures total); four highlights below:

| RBF Kernel SVM (Ch. 07) | EM / Gaussian Mixture Model (Ch. 09) |
| :---: | :---: |
| ![RBF SVM](ch07-svm/fig/svm_iris_rbf.png) | ![EM GMM](ch09-em/fig/em_gmm_iris.png) |
| **SVD Image Compression (Ch. 15)** | **Synthetic Network PageRank (Ch. 21)** |
| ![SVD Compression](ch15-svd/fig/svd_compression_grid.png) | ![PageRank](ch21-pagerank/fig/pagerank_synthetic.png) |

## Implemented Chapters (19 Models)

| Directory | Textbook Chapter | Core Algorithms |
| --- | --- | --- |
| `ch02-perceptron` | Ch. 2 Perceptron | Primal & Dual Perceptron |
| `ch03-knn` | Ch. 3 k-Nearest Neighbors | kNN & KD-Tree |
| `ch04a-naive-bayes` | Ch. 4.1 Naive Bayes | Maximum Likelihood Naive Bayes |
| `ch04b-bayes-estimation` | Ch. 4.2 Bayesian Estimation | Laplace-Smoothed Naive Bayes |
| `ch05-decision-tree` | Ch. 5 Decision Trees | ID3, C4.5 & CART |
| `ch06-logistic-maxent` | Ch. 6 Logistic & MaxEnt | Logistic Regression & Maximum Entropy (IIS) |
| `ch07-svm` | Ch. 7 Support Vector Machines | Soft-Margin SVM (SMO + Kernel Trick) |
| `ch08-boosting` | Ch. 8 Boosting | AdaBoost |
| `ch09-em` | Ch. 9 EM Algorithm | Three-Coin Model & Gaussian Mixture Model (GMM) |
| `ch10-hmm` | Ch. 10 Hidden Markov Models | Forward-Backward, Viterbi & Baum-Welch |
| `ch11-crf` | Ch. 11 Conditional Random Fields | Linear-Chain CRF |
| `ch14-clustering` | Ch. 14 Clustering | K-Means, AGNES (Hierarchical) & DBSCAN |
| `ch15-svd` | Ch. 15 Singular Value Decomposition | Power-Iteration SVD & Image Compression |
| `ch16-pca` | Ch. 16 Principal Component Analysis | PCA via Spectral/SVD Decomposition |
| `ch17-lsa` | Ch. 17 Latent Semantic Analysis | Truncated-SVD Topic Modeling |
| `ch18-plsa` | Ch. 18 Probabilistic LSA | EM-Based Probabilistic Topic Model |
| `ch19-mcmc` | Ch. 19 MCMC | Metropolis-Hastings & Gibbs Sampling |
| `ch20-lda` | Ch. 20 Latent Dirichlet Allocation | Collapsed Gibbs Sampling LDA |
| `ch21-pagerank` | Ch. 21 PageRank | Power-Iteration Graph Ranking |

## Study and verification

AI-assisted learning material, not official textbook content or a record of personal mastery. Use the [study sequence and exercises](STUDY.md) and [dataset provenance](data/README.md).

## Quick Start & Tests

```bash
python -m pip install -r requirements.txt
python run_demos.py --list
python run_demos.py ch02-perceptron ch07-svm
python -W error::RuntimeWarning -m unittest discover -s tests
```

## Related Open-Source CS & AI Self-Study Projects

Part of an interconnected open-source Computer Science & AI self-study curriculum:

| Stage | Repository | Topic & Format |
| --- | --- | --- |
| Math Foundation | [discrete-mathematics](https://github.com/Yuze-Li2026/discrete-mathematics) | MIT 6.042J (Fall 2010) 25-lecture Chinese notes, exercises, cheatsheet & Python verifier |
| Math Foundation | [linear-algebra-map](https://github.com/Yuze-Li2026/linear-algebra-map) | MIT 18.06 (Gilbert Strang) 30-concept Obsidian knowledge graph & prerequisite DAG |
| Algorithms & DS | [algorithm-atlas](https://github.com/Yuze-Li2026/algorithm-atlas) | Interactive algorithm atlas (12 branches, 135 topics, spaced repetition, Web/Android/Windows) |
| Statistical ML | [stat-learning-numpy](https://github.com/Yuze-Li2026/stat-learning-numpy) | Pure-NumPy from-scratch implementations of Li Hang's *Statistical Learning Method* (19 chapters) |
| Modern ML & LLM | [machine-learning-dojo](https://github.com/Yuze-Li2026/machine-learning-dojo) | 15 interactive pure-NumPy ML & Transformer/Micro-GPT units with live computation visualizations |
