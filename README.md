# Supply Chain Network Credit Contagion (SCNCC)

[![Live Dashboard](https://img.shields.io/badge/Live_Demo-Interactive_Dashboard-0066cc?style=for-the-badge)](https://vardhan-19.github.io/Supply-Chain-Network-Credit-Contagion/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](#)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](#)
[![PyG](https://img.shields.io/badge/PyG-2.3+-3c2179.svg)](#)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)](#)
[![React 19](https://img.shields.io/badge/React-19-61dafb.svg)](#)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](#)

**Supply Chain Network Credit Contagion (SCNCC)** is a quantitative credit risk and systemic stress-testing platform that models multi-tier default propagation across the global automotive manufacturing network using Relational Graph Neural Networks (R-GCN), iterative DebtRank contagion, and Basel III Expected Loss mechanics.

> **Live Web Application:** Launch the **[Interactive Supply Chain Risk Dashboard](https://vardhan-19.github.io/Supply-Chain-Network-Credit-Contagion/)** (automatically deployed via GitHub Actions with full WebGL topology rendering and instant counterfactual shock simulations) • [Mathematical Monograph](SUMMARY.md) • [Technical Report (PDF)](docs/SCNCC_Project_Report.pdf)

---

## 1. Executive Overview

Traditional corporate credit rating methodologies (e.g., Altman Z-Score, Merton structural models) evaluate entities in isolation using static balance sheet ratios. Modern corporate insolvencies, however, are fundamentally network-propagated: distress at a critical Tier-1 component manufacturer cascades through trade credit exposures, component shortages, and operational bottlenecks to counterparties globally.

Grounded in econometric and graph machine learning research (**Mojdehi et al., 2025**; **Liu, 2025**; **Battiston et al., 2012**; **Jacobson & von Schedvin, 2015**), **Supply Chain Network Credit Contagion (SCNCC)** models the global automotive ecosystem as a directed, edge-weighted property graph:
- **116 Consolidated Legal Obligors**: USD-normalized global OEMs, Tier-1 module conglomerates, Tier-2 semiconductor fabricators, and battery/raw-material bottlenecks (`SK On`, `Envision AESC`, `TSMC`, `SQM`, etc. preserved under legal-obligor consolidation).
- **1,067 Typed Directed Dependencies (`845` Coalesced Counterparty Pairs)**: Commercial supply flows (`tier1_supplier`, `tier2_supplier_semiconductor`, `tier2_supplier_battery`, `raw_material_supplier`), bilateral `trade_credit`, and `ownership` relationships (modeled following Liu, 2025).
- **Relational GNN + Monotonic DebtRank (`SupplyChainRGCN` + `DebtRank`)**: A 2-layer Relational Graph Convolutional Network (`RGCNConv`, Schlichtkrull et al., 2018) combining 22 non-leaking features (14 continuous USD/ratio/centrality predictors incl. `upstream_pagerank` + 8 missingness `0/1` flags), Platt + King–Zeng TTC 1Y PD calibration, and decoupled monotonic structural shock contagion.
- **Systemic Contagion Simulation**:
  - **SCR-NR (Node Default Shock)**: Simulates total corporate liquidation and incident edge severance.
  - **SCR-ER (Edge Severance Shock)**: Simulates targeted bilateral supply embargoes or contract terminations.
- **Interactive Cockpit**: 2D force-directed WebGL dashboard for real-time portfolio exploration, stress testing, and Basel III expected loss calculations.

---

## 2. System Architecture

```mermaid
graph TD
    A[SEC 10-K / 20-F Filings & Financial Reports] --> B[Entity Resolution & Network Extraction]
    B --> C[(Resolved Graph: 116 Obligors, 1,067 Typed Links)]
    C --> D[Feature Engineering: 14 Continuous USD + Centralities + 8 Imputed Flags]
    D --> E[PyTorch Geometric Data Pipeline - 5-Fold StratifiedGroupKFold]
    E --> F[SupplyChainRGCN + Platt/King-Zeng Calibration + DebtRank]
    F --> G[FastAPI REST Service :8001]
    G --> H[Contagion Engine: SCR-NR & SCR-ER Stress Testing]
    H --> I[Basel III Expected Loss Calculator]
    I --> J[React 19 + Vite Dashboard :5173]
    G --> J
```

---

## 3. Mathematical & Econometric Foundations

The quantitative foundations of SCNCC synthesize classical credit risk benchmarks with recent advancements in supply chain graph neural networks and dynamic default contagion.

### 3.1 Ground Truth Default Formulation (Altman Z)
Ground truth financial distress supervision is established via the classical manufacturing discriminant formulation of **Altman (1968, 1983)**:

$$
Z = 1.2 X_1 + 1.4 X_2 + 3.3 X_3 + 0.6 X_4 + 1.0 X_5
$$

Where:
- $X_1 = \text{Working Capital} / \text{Total Assets}$ (Short-term liquidity)
- $X_2 = \text{Retained Earnings} / \text{Total Assets}$ (Cumulative profitability)
- $X_3 = \text{EBIT} / \text{Total Assets}$ (Operating efficiency)
- $X_4 = \text{Market Cap} / \text{Total Debt}$ (Market leverage)
- $X_5 = \text{Revenue} / \text{Total Assets}$ (Asset turnover)

**Classification Threshold:**
- $Z \le 1.81 \implies \text{Distress Zone} \implies y = 1$
- $Z > 1.81 \implies \text{Safe / Grey Zone} \implies y = 0$

### 3.2 Transmission Weight & Temporal Decay ($w_{ij}$)
Following multi-relational enterprise relationship weighting (**Liu, 2025**) and empirical temporal recency discounting relative to reference year 2025, the edge contagion transmission coefficient $w_{ij} \in (0, 1]$ models normalized structural link intensity from counterparty $i$ to $j$:

$$
C_{ij}^* = \frac{\ln(1 + C_{ij})}{\max_{(u,v)} \ln(1 + C_{uv})}
$$

$$
S_{ij} = \text{Confidence}_{ij} + 1.0 \cdot \text{Ownership}_{ij} + 0.5 \cdot C_{ij}^*
$$

$$
D_{ij} = \exp\left(-0.20 \times (2025 - t_{ij})\right)
$$

$$
w_{ij} = \text{Normalize}\left(S_{ij} \times D_{ij}\right)
$$

Where:
- $C_{ij}$: Bilateral trade credit volume in USD (used structurally in Jacobson & von Schedvin, 2015 AR transmission).
- $S_{ij}$: Commercial dependency transmission score across supply and equity ownership links (following Liu, 2025).
- $D_{ij} = \exp(-0.20 \cdot \max(0, 2025 - t_{ij}))$: Heuristic exponential temporal recency factor discounting aged relationship disclosures.
- $w_{ij} = (S_{ij} D_{ij}) / \max_{(u,v)}(S_{uv} D_{uv}) \in (0, 1]$: Max-normalized transmission weight preserving non-zero signal on active multi-year contracts.

### 3.3 Basel III Credit Risk, Calibration & Systemic Expected Loss
Under the **Basel Committee on Banking Supervision (BCBS d424, Dec 2017)** Foundation Internal Ratings-Based (F-IRB) corporate benchmark and network DebtRank / clearing formulations (Battiston et al., 2012; Eisenberg & Noe, 2001):

- **Exposure at Default (EAD):** 55-day Days Sales Outstanding (DSO) receivables turnover proxy (~15.07% of annual USD revenue):
$$
\text{EAD}_i = \frac{55}{365} \times \text{Revenue}_i \approx 0.150685 \times \text{Revenue}_i
$$

- **Loss Given Default (LGD):** BCBS d424 (2017) senior unsecured non-financial corporate F-IRB parameter:
$$
\text{LGD} = 0.40
$$

- **Baseline Expected Loss (EL):**
$$
\text{EL}_i = \text{PD}_i \times \text{LGD} \times \text{EAD}_i
$$

- **Systemic Risk Contribution ($\Delta \text{EL}$):** Net incremental dollar distress transmitted downstream to counterparties (excluding target entity $k$):
$$
\Delta \text{EL}_{\text{systemic}} = \sum_{k \neq \text{target}} \max\left(0, \; \text{EL}_k^{\text{shocked}} - \text{EL}_k^{\text{baseline}}\right)
$$

---

## 4. Input Features & Cross-Validated Benchmarks

Grounded in hybrid topological and financial credit modeling (**Mojdehi, Amiri, & Haddadi, IEEE Access, 2025**), each node integrates 14 continuous predictors (signed-`log1p` USD `revenue`, `total_debt`, `market_cap`, decimal accounting ratios including `debt_to_equity`, and `w_ij`-weighted downstream and `G.reverse` upstream centralities including `upstream_pagerank`) plus 8 binary `*_imputed` missingness flags (`D = 22`). Target proxies (`altman_z_score`, `default_label`) are strictly excluded from input features, and all scalers and balanced class weights are fit strictly inside training folds under shared **5-fold `StratifiedGroupKFold`** splits clustered by corporate ownership groups.

| # | Feature Name | Domain | Structural Significance | Methodological Reference |
|:---:|---|---|---|---|
| 1 | `revenue` (`log1p`) | Financial | Operating scale (USD) | Corporate Scale Benchmark |
| 2 | `total_debt` (`log1p`) | Financial | Total obligations (USD) | Solvency Claim Benchmark |
| 3 | `market_cap` (`log1p`) | Financial | Market equity value (USD) | Equity Buffer (Merton, 1974) |
| 4 | `current_ratio` | Financial | Short-term liquidity buffer | Working Capital Coverage |
| 5 | `debt_to_equity` | Financial | Decimal capital structure leverage | Financial Risk Multiplier |
| 6 | `profit_margin` | Financial | Operating profitability | Operating Efficiency |
| 7 | `revenue_growth` | Financial | YoY revenue expansion rate | Growth Trajectory |
| 8 | `roa` | Financial | Return on assets efficiency | Asset Productivity |
| 9–14 | `betweenness`, `eigenvector`, `pagerank`, `upstream_pagerank`, `upstream_eigenvector`, `clustering` | Topological | Downstream bottlenecks & upstream chokepoint centrality (`G.reverse` weighted) | Mojdehi et al. (2025) / Battiston et al. (2012) |
| 15–22 | `*_imputed` (`0/1` flags) | Missingness | Disclosure awareness indicators for private / partial obligors | Institutional Credit Practice |

**5-Fold `StratifiedGroupKFold` Out-of-Fold Benchmarks (`N = 116`, `N_pos = 21`, `23` Countries):**
- **`SupplyChainRGCN`** *(Selected 2-layer Relational GCN across 6 typed channels)*: `ROC-AUC = 0.8346`, `PR-AUC = 0.6864`, `F1 = 0.5714`, `Brier = 0.0960`, **`ECE = 0.0298`** (lowest calibration error), calibrated `mean(P_distress) = 0.1778` (vs empirical `0.1810`) mapped via King–Zeng prior shift onto a `2.0%` Through-The-Cycle regulatory prior (`tau_ttc = 0.02`).
- **`LogisticRegression`** *(tabular + centrality baseline)*: `ROC-AUC = 0.8812`, `PR-AUC = 0.8135`, `F1 = 0.7500`, `Brier = 0.0654`, `ECE = 0.0583`.
- **`FeatureOnlyMLP`** *(node-feature MLP baseline)*: `ROC-AUC = 0.8657`, `PR-AUC = 0.6637`, `F1 = 0.6154`, `Brier = 0.0943`, `ECE = 0.0565`.
- **`SupplyChainGNN`** *(isotropic `GCNConv` baseline)*: `ROC-AUC = 0.8296`, `PR-AUC = 0.7011`, `F1 = 0.6286`, `Brier = 0.0920`, `ECE = 0.0570`.

Because cross-sectional accounting labels correlate strongly with own-firm financial ratios at `N = 116`, linear baselines achieve competitive static classification AUC while the well-calibrated **`SupplyChainRGCN`** + monotonic **DebtRank** simulator models directed systemic shock propagation with strict non-negativity (`min(delta_pd) >= 0.0`).

---

## 5. Empirical Findings

Full-universe `116`-obligor and `845`-directed-link stress testing under BCBS d424 (`LGD = 0.40`, 55-day DSO `EAD`) demonstrates:
1. **Tier-1 & Silicon Bottleneck Hubs:** Insolvency of global integrators and upstream chip/chemical suppliers drives top systemic contagion: **Robert Bosch (`$6.69B`)**, **BASF (`$6.64B`)**, **Continental AG (`$6.58B`)**, **Ford Motor (`$6.49B`)**, and **TSMC (`$6.47B`, inducing `+15.08%` PD surge on Nvidia Corp and `+15.12%` on Infineon)**.
2. **Upstream Commodity Multiplier:** **SQM** (`$4.58B` annual lithium revenue) imposes **`$2.50B`** in downstream battery-chain contagion loss (>54% of its own annual revenue).
3. **Upstream Receivables & Equity Contagion:** Combining DebtRank operational starvation with Jacobson–von Schedvin accounts-receivable write-downs captures backward stress propagation — **Polestar** (`$2.03B` rev) default transmits **`$0.323B` (`$323M`)** upstream onto suppliers and equity parents, while **Marelli** transmits **`$1.062B`**.
4. **Bilateral Link Asymmetry:** Severing **`TSMC -> Nvidia Corp`** triggers **`$4.76B`** in downstream expected loss, whereas severing diversified/marginal equity links (e.g., **`Mahindra & Mahindra -> Pininfarina`**, `$0.003B`) remains localized.

---

## 6. Installation & Quickstart

### Environment Setup

#### Option A: Conda
```bash
git clone https://github.com/vardhan-19/Supply-Chain-Network-Credit-Contagion.git
cd Supply-Chain-Network-Credit-Contagion
conda env create -f environment.yml
conda activate scncc_env
npm --prefix frontend install
```

#### Option B: Pip
```bash
git clone https://github.com/vardhan-19/Supply-Chain-Network-Credit-Contagion.git
cd Supply-Chain-Network-Credit-Contagion
pip install -r requirements.txt
npm --prefix frontend install
```

### Running Locally
```bash
npm run dev
```
- **Dashboard:** `http://localhost:5173`
- **API Documentation:** `http://localhost:8001/docs`
- **Health Check:** `http://localhost:8001/health`

### Automated Testing
```bash
pytest
```

---

## 7. Repository Structure

```
Supply-Chain-Network-Credit-Contagion/
├── README.md                    # Project documentation & architecture
├── SUMMARY.md                   # Mathematical monograph & proofs
├── pytest.ini                   # Pytest discovery configuration
├── requirements.txt             # Pip dependency specifications
├── environment.yml              # Conda environment specifications
├── package.json                 # Dev process orchestrator
├── api/
│   ├── main.py                  # FastAPI REST service
│   └── __init__.py
├── model/
│   ├── gnn_model.py             # FeatureOnlyMLP, SupplyChainGNN & SupplyChainRGCN
│   ├── gnn_dataset.py           # Leak-free PyG dataset builder (signed log1p & fold scaling)
│   ├── cv_splits.py             # Shared 5-fold StratifiedGroupKFold corporate clusters
│   ├── calibration.py           # Platt/Temperature scaling & King-Zeng TTC PD prior shift
│   ├── train_gnn.py             # Multi-architecture 5-fold CV benchmark & calibration
│   ├── baseline_model.py        # 5-fold StratifiedGroupKFold logistic baseline
│   ├── weights/                 # Trained SupplyChainRGCN checkpoint & calibration metadata
│   └── evaluation/              # Benchmark validation metrics & CV splits
├── simulation/
│   ├── shock.py                 # SCR-NR and SCR-ER graph mutation operators
│   ├── risk_metrics.py          # Basel III EAD/EL and systemic loss metrics
│   └── stress_test.py           # Contagion simulation orchestrator
├── graph/
│   ├── build_graph.py           # NetworkX graph constructor
│   └── network_metrics.py       # Centrality computation routines
├── frontend/                    # React 19 + WebGL dashboard
├── data/
│   ├── raw/anchor_companies.csv # Reference seed company dataset
│   └── processed/               # Multi-relational edge & feature matrices
├── tests/
│   ├── test_api.py              # REST API endpoint and contract tests
│   ├── test_simulation.py       # Stress testing & risk calculation tests
│   └── test_graph.py            # Graph construction and centrality tests
└── docs/
    ├── SCNCC_Project_Report.pdf         # Technical project report (PDF)
    └── SCNCC_Complete_Documentation.pdf # Complete project guide & interview playbook (PDF)
```

---

## 8. Academic References & Literature Citations

The mathematical formulations, network structures, and contagion dynamics in SCNCC are directly grounded in the following foundational literature:

### 8.1 Primary Research Papers & Methodological Foundations

1. **Mojdehi, K. F., Amiri, B., & Haddadi, A. (2025).** *A Novel Hybrid Model for Credit Risk Assessment of Supply Chain Finance Based on Topological Data Analysis and Graph Neural Network.* **IEEE Access**, vol. 13, pp. 13101–13127. [doi:10.1109/ACCESS.2025.3528373](https://doi.org/10.1109/ACCESS.2025.3528373)
   - *Framework taken:* Hybrid feature integration combining firm accounting ratios with network topological centralities into GNN input tensors.

2. **Liu, K. (2025).** *Construction of Enterprise Credit Risk Assessment Model Driven by Graph Neural Network.* In **Proceedings of the 2025 International Conference on Artificial Intelligence and Digital Finance (AIDF 2025)**, Chengdu, China, ACM, pp. 80–85. [doi:10.1145/3764727.3764741](https://doi.org/10.1145/3764727.3764741)
   - *Framework taken:* Heterogeneous multi-tier automotive supply network graph formulation (OEMs, Tier-1, Tier-2) and multi-relational edge weighting.

3. **Geng, X., Han, B., Yang, D., & Zhao, J. (2024).** *Credit risk contagion of supply chain finance: An empirical analysis of supply chain listed companies.* **PLoS ONE**, vol. 19, no. 8, p. e0306724. [doi:10.1371/journal.pone.0306724](https://doi.org/10.1371/journal.pone.0306724)
   - *Framework taken:* Empirical documentation of asymmetric credit risk transmission in listed supply chain pairs.

4. **Battiston, S., Puliga, M., Kaushik, R., Tasca, P., & Caldarelli, G. (2012).** *DebtRank: Too Central to Fail? Financial Networks, the FED and Systemic Risk.* **Scientific Reports**, vol. 2, 541. & **Jacobson, T., & von Schedvin, E. (2015).** *Trade Credit and the Propagation of Corporate Failure.* **Econometrica**, vol. 83, no. 4, pp. 1315–1371.
   - *Framework taken:* Monotonic iterative DebtRank distress propagation and upstream accounts-receivable loss transmission across trade credit links.

### 8.2 Foundational Financial, Calibration, Regulatory & GNN Baselines

5. **Altman, E. I. (1968).** *Financial Ratios, Discriminant Analysis and the Prediction of Corporate Bankruptcy.* **The Journal of Finance**, vol. 23, no. 4, pp. 589–609. [doi:10.1111/j.1540-6261.1968.tb00843.x](https://doi.org/10.1111/j.1540-6261.1968.tb00843.x)
   - *Framework taken:* Modified EV-Altman Z proxy distress screening threshold ($Z \le 1.81$) plus documented legal filing overrides (Marelli Ch. 11).

6. **Basel Committee on Banking Supervision (2017).** *Basel III: Finalising post-crisis reforms (BCBS d424).* Bank for International Settlements (BIS).
   - *Framework taken:* Foundation Internal Ratings-Based (F-IRB) corporate Loss Given Default ($\text{LGD} = 0.40$), 55-day DSO receivables Exposure at Default proxy ($\text{EAD} = \frac{55}{365} \times \text{Revenue}$), and $\text{EL} = \text{PD}_{\text{ttc}} \times \text{LGD} \times \text{EAD}$.

7. **Schlichtkrull, M. et al. (2018)** (R-GCN, ESWC), **King, G., & Zeng, L. (2001)** (*Logistic Regression in Rare Events Data*, Political Analysis), **Guo, C. et al. (2017)** (Temperature Scaling, ICML), & **Barrot, J.-N., & Sauvagnat, J. (2016)** (QJE input specificity).

8. **Eisenberg, L., & Noe, T. H. (2001).** *Systemic risk in financial systems.* **Management Science**, vol. 47, no. 2, pp. 236–249. [doi:10.1287/mnsc.47.2.236.9835](https://doi.org/10.1287/mnsc.47.2.236.9835)
   - *Framework taken:* Clearing vector formulation for multi-obligor network systemic risk.

9. **Gai, P., & Kapadia, S. (2010).** *Contagion in financial networks.* **Proceedings of the Royal Society A**, vol. 466, no. 2120, pp. 2401–2423. [doi:10.1098/rspa.2009.0410](https://doi.org/10.1098/rspa.2009.0410)
   - *Framework taken:* Network fragility, connectivity thresholds, and shock propagation dynamics.

10. **Acemoglu, D., Ozdaglar, A., & Tahbaz-Salehi, A. (2015).** *Systemic risk and stability in financial networks.* **American Economic Review**, vol. 105, no. 2, pp. 564–608. [doi:10.1257/aer.20130456](https://doi.org/10.1257/aer.20130456)
   - *Framework taken:* Macroeconomic volatility amplification across inter-firm input-output network linkages.

11. **Merton, R. C. (1974).** *On the Pricing of Corporate Debt: The Risk Structure of Interest Rates.* **The Journal of Finance**, vol. 29, no. 2, pp. 449–470. [doi:10.1111/j.1540-6261.1974.tb03058.x](https://doi.org/10.1111/j.1540-6261.1974.tb03058.x)
    - *Framework taken:* Option-theoretic structural default threshold and equity market valuation buffer.

### 8.3 Comparative Theoretical Synthesis

| Dimension | Mojdehi et al. (2025) | Liu (2025) | Geng et al. (2024) | SCNCC Framework (Ours) |
|---|---|---|---|---|
| **Industry Domain** | Supply Chain Finance / SMEs | 800 Listed Auto Enterprises | Listed Supply Chain Firms | Global Multi-Tier Automotive Ecosystem |
| **Network Scale** | Regional SME Network | 800 Nodes | Listed Corporate Pairs | **116 Legal Obligors, 1,067 Typed Edges** |
| **Edge Semantics** | Proximity / Distance Graph | Multi-Relational (Supply, Equity) | Bilateral Trade Credit Links | Directed Physical Supply, Trade Credit, Ownership (6 Channels) |
| **Edge Weighting** | Topological Adjacency | Attention Coefficients | Coupled Jump Intensity | Max-Normalized Recency Decay around 2025 |
| **Predictor Set** | Accounting + TDA/Centralities | 20 Accounting Ratios | Micro Ratios + Macro Factors | **22 Features** (14 Continuous USD + Centralities + 8 Imputed Flags) |
| **Model Architecture**| BallMapper + GNN Hybrid | Graph Attention Network (GAT) | Cox-Copula Stochastic Model | Relational GCN (`RGCNConv`) + Platt & King–Zeng Calibration |
| **Stress Testing** | None (Static Classification) | None (Static Classification) | Dynamic Hazard Rate Jumps | Dynamic SCR-NR (Node Default) & SCR-ER (Edge Severance) |
| **Regulatory Metrics**| Accuracy / F1-Score | Weighted F1 / AUC-ROC | Contagion Probability | Basel III F-IRB Expected Loss ($\Delta \text{EL}$) & Systemic Loss (\$M) |
