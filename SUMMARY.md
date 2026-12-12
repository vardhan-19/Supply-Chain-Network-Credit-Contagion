# Supply Chain Network Credit Contagion (SCNCC)
## Mathematical Foundations, Graph Neural Network Architecture, and Contagion Stress Testing

[Interactive Dashboard](https://vardhan-19.github.io/Supply-Chain-Network-Credit-Contagion/) • [Project Overview](README.md) • [Project Report (PDF)](docs/SCNCC_Project_Report.pdf)

> **Author:** Harshvardhan Upadhyaya  
> **Topic:** Quantitative Credit Risk, Graph Machine Learning, Contagion Simulation, and Regulatory Basel Expected Loss  
> **Target Domain:** Global Automotive Manufacturing & Multi-Tier Supply Chain Ecosystem  
> **Interactive Online Demo:** [https://vardhan-19.github.io/Supply-Chain-Network-Credit-Contagion/](https://vardhan-19.github.io/Supply-Chain-Network-Credit-Contagion/)  
> **Master Reference:** [`docs/SCNCC_Research_Report.tex`](file:///d:/Supply%20Chain%20Network%20Credit%20Contagion/docs/SCNCC_Research_Report.tex) / [`docs/SCNCC_Project_Report.pdf`](file:///d:/Supply%20Chain%20Network%20Credit%20Contagion/docs/SCNCC_Project_Report.pdf)

---

## 1. Executive Summary & Problem Formulation

### 1.1 The Structural Blindspot of Classical Credit Risk Models
Quantitative credit risk measurement over the past five decades has rested on three primary modeling pillars:
1. **Accounting-Based Multivariate Discriminant Analysis:** Classic discriminant models (Altman Z-Score, 1968; Ohlson O-Score, 1980) map historical accounting ratios into a static probability of insolvency or discriminant boundary.
2. **Option-Theoretic Structural Models:** The Merton (1974) and KMV frameworks model corporate equity as a European call option on firm asset value $V_t$, asserting that default occurs when asset value drops below contractual debt obligations $B$ at maturity horizon $T$ ($V_T < B$).
3. **Macroeconomic Portfolio Factor Models:** The regulatory Basel II/III Foundation Internal Ratings-Based (F-IRB) framework and industry credit portfolio models (CreditMetrics, CreditRisk+, CreditPortfolioView) model default correlation across obligors by conditioning default events on a common latent macroeconomic factor $Z \sim \mathcal{N}(0, 1)$:
   $$Y_i = \sqrt{\rho_i} \, Z + \sqrt{1 - \rho_i} \, \epsilon_i$$
   where $\rho_i \in [0.12, 0.24]$ is the regulatory asset correlation parameter and $\epsilon_i \sim \mathcal{N}(0, 1)$ is obligor idiosyncratic noise.

#### The Fatal Assumption: Conditional Independence
All three classical paradigms rely on the fundamental premise of **conditional independence**:
$$\mathbb{P}(D_i = 1, \, D_j = 1 \mid Z) = \mathbb{P}(D_i = 1 \mid Z) \times \mathbb{P}(D_j = 1 \mid Z)$$
This assumes that once aggregate macroeconomic conditions ($Z$) are accounted for, default events between firm $i$ and firm $j$ are statistically independent.

In modern global manufacturing ecosystems, **this assumption fails catastrophically**. Firms do not interact solely through broad macroeconomic tides. Instead, they are bound together by directed physical supply chains, multi-year component delivery contracts, and bilateral trade credit arrangements. When an indispensable tier-2 semiconductor supplier or tier-1 brake assembler undergoes insolvency or production halts, downstream assembly lines freeze immediately—regardless of whether broader GDP is expanding or contracting.

---

### 1.2 Automotive Industry Architecture and Vulnerabilities
The automotive industry exhibits structural characteristics that make it exceptionally prone to network contagion:
- **Strict Hierarchical Echelons:**
  - **Original Equipment Manufacturers (OEMs):** Final system integrators and brand owners (e.g., Toyota, Volkswagen Group, General Motors, Ford, Stellantis, BMW, Tesla).
  - **Tier-1 Suppliers:** Direct module manufacturers delivering complete integrated assemblies like electronic control units (ECUs), braking systems, transmissions, and dashboards (e.g., Robert Bosch, Continental AG, Denso, Magna International, Aptiv).
  - **Tier-2 & Specialized Sub-Suppliers:** Providers of discrete microcontrollers, lithium-ion battery cells, refined battery-grade lithium chemicals, and structural polymers (e.g., TSMC, Onsemi, NXP Semiconductors, CATL, Panasonic Energy, SQM).
- **Just-In-Time (JIT) Lean Working Capital:** Inventory buffers across assembly plants are maintained at ultra-lean levels (often only a few days or hours of stock). A single missing microchip or casting halts final assembly.
- **High Switching Friction & Asset Specificity:** Automotive components undergo rigorous safety certifications (ISO 26262, AEC-Q100). Re-qualifying a replacement supplier takes **12 to 24 months**. Thus, operational disruption cannot be resolved through immediate spot-market substitution.
- **Bilateral Trade Credit Exposure:** Tier-1 and Tier-2 suppliers routinely deliver goods under 30- to 90-day deferred payment terms (accounts receivable). Liquidity distress at a downstream assembler cascades backward into working capital starvation for upstream suppliers.

---

### 1.3 What SCNCC Does & System Architecture
The **Supply Chain Network Credit Contagion (SCNCC)** platform resolves this structural blindspot by treating the automotive ecosystem as a directed, edge-weighted, node-attributed property graph. Grounded in the multi-relational enterprise network modeling of **Liu (ACM AIDF, 2025)**, the hybrid topological feature paradigm of **Mojdehi, Amiri, & Haddadi (IEEE Access, 2025)**, the monotonic **DebtRank** clearing cascade of **Battiston et al. (2012)**, and the empirical trade-credit contagion of **Jacobson & von Schedvin (Econometrica, 2015)**, SCNCC parameterizes the network as:
$$\mathcal{G} = (\mathcal{V}, \mathcal{E}, \mathbf{X}, \mathbf{W})$$
- $N = 116$ resolved global legal obligors ($\mathcal{V}$, consolidated from 174 raw entries with full USD FX normalization).
- $|\mathcal{E}_{\text{typed}}| = 1,067$ validated multi-relational directed links ($|\mathcal{E}_{\text{coalesced}}| = 845$ unique counterparty pairs across 6 edge channels, following Liu, 2025).
- $\mathbf{X} \in \mathbb{R}^{116 \times 22}$ leak-free node feature tensor (14 continuous signed-`log1p` USD / decimal-ratio / downstream & upstream `w_ij`-weighted centralities + 8 integer `0/1` missingness flags).
- $\mathbf{W} \in (0, 1]^{1,067}$ max-normalized continuous transmission weights with heuristic exponential recency decay around reference year 2025.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                            1. DATA INGESTION                                │
│   SEC 10-K/20-F Filings, Annual Reports ──► 116 Obligors, 1,067 Typed Links  │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                  2. FEATURE ENGINEERING & LEAKAGE PROOF                     │
│   • 8 USD Financial Ratios + 6 Topological Centralities + 8 Missingness Flags│
│   • Strict Exclusion of Altman Z-Score & Target Label (Prevents Leakage)   │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                3. GRAPH NEURAL NETWORK (SupplyChainRGCN)                    │
│   • 2-Layer Relational RGCNConv Architecture across 6 Edge Channels        │
│   • Fold-Level Inverse Class Weighting (18.10% Distressed vs. 81.90% Safe)  │
│   • Predicts Calibrated Baseline Probability of Default (PD_i)             │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                 4. DYNAMIC CONTAGION STRESS TESTING ENGINE                  │
│   • SCR-NR (Node Removal Shock): Feature Annihilation + Edge Incineration   │
│   • SCR-ER (Edge Severance Shock): Targeted Bilateral Contract Rupture      │
│   • Basel F-IRB Loss Engine: EAD = (55/365)*Revenue, LGD = 0.40 (BCBS d424) │
│   • Systemic Risk Contribution: SRC = Σ max(0, ΔPD_i) * LGD * EAD_i        │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                   5. EXECUTIVE RISK COCKPIT (FRONTEND)                      │
│   • WebGL Force-Directed 2D Graph Engine with Dynamic Node Stress Visuals   │
│   • Real-Time Contagion Simulation (<150ms FastAPI Response)                │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Complete Mathematical Formulation

### 2.1 Ground Truth Supervision: Altman Z-Score Formulation
Ground truth default supervision labels are derived from Altman's (1968) manufacturing discriminant function:
$$Z_i = 1.2 X_{i,1} + 1.4 X_{i,2} + 3.3 X_{i,3} + 0.6 X_{i,4} + 1.0 X_{i,5}$$

Where the standardized financial ratios are computed via robust corporate proxies:
- **Total Assets Proxy:** $\text{TA}_i = \text{Debt}_i + \text{MarketCap}_i$
- **Working Capital Proxy:** $\text{WC}_i = (\text{CurrentRatio}_i - 1.0) \times (0.40 \cdot \text{Debt}_i)$
- **Retained Earnings Proxy:** $\text{RE}_i = 0.50 \cdot \text{ProfitMargin}_i \cdot \text{revenue}_i$ (Fallback: $0.50 \cdot \text{roa}_i \cdot \text{TA}_i$)
- **Operating Income Proxy:** $\text{EBIT}_i = \frac{\text{ProfitMargin}_i \cdot \text{revenue}_i}{0.65}$ (Fallback: $\frac{\text{roa}_i \cdot \text{TA}_i}{0.65}$)
- **Total Debt (Liabilities):** $\text{TL}_i = \text{Debt}_i$

The 5 component ratios are:
$$X_{i,1} = \frac{\text{WC}_i}{\text{TA}_i}, \quad X_{i,2} = \frac{\text{RE}_i}{\text{TA}_i}, \quad X_{i,3} = \frac{\text{EBIT}_i}{\text{TA}_i}, \quad X_{i,4} = \frac{\text{MarketCap}_i}{\text{Debt}_i}, \quad X_{i,5} = \frac{\text{revenue}_i}{\text{TA}_i}$$

#### Binary Supervision Classification
Following classical credit distress benchmarks:
$$y_i = \begin{cases} 1 & \text{if } Z_i \le 1.81 \quad (\text{Distressed / Default}) \\ 0 & \text{if } Z_i > 1.81 \quad (\text{Safe / Healthy}) \end{cases}$$

---

### 2.2 Formal Proof of Data Leakage Prevention

**Theorem (Non-Trivial Structural Learning Boundary):**  
Let $\mathcal{F}_{\mathbf{X}} = \sigma(\{\mathbf{x}_i\}_{i=1}^N)$ be the $\sigma$-algebra generated by the node features, and let target label $y_i = \mathbb{I}[Z_i \le 1.81]$. If $Z_i \in \mathcal{F}_{\mathbf{X}}$, the optimal Bayes classifier:
$$f^*(v_i) = \arg\min_f \mathbb{E}[\ell(f(\mathbf{x}_i), y_i)]$$
collapses to a trivial deterministic step function $f^*(\mathbf{x}_i) = \mathbb{I}[Z_i \le 1.81]$, achieving zero empirical training error with identically zero gradient propagation to the graph convolutional parameters $\mathbf{\Theta}_{\text{GCN}}$:
$$\nabla_{\mathbf{\Theta}_{\text{GCN}}} \mathcal{L} = \mathbf{0}$$

**Proof:**  
If $Z_i$ is included in $\mathbf{x}_i$, a two-layer neural network can parameterize a linear hyperplane $w \cdot Z_i + b$ with $w = -M$ and $b = 1.81 M$ for arbitrarily large $M > 0$. The logistic sigmoid or softmax function yields:
$$\sigma(-M(Z_i - 1.81)) \xrightarrow{M \to \infty} \mathbb{I}[Z_i \le 1.81]$$
Because empirical cross-entropy loss reaches its global minimum exclusively through this single scalar feature, all backpropagated gradients to the graph neighborhood aggregation layers vanish. Consequently, the mutual information between predictions and graph topology is zero:
$$I(f(\mathbf{x}_i); \, \mathcal{E}, \mathbf{W}) = 0$$
By strictly enforcing $Z_i \notin \mathbf{X}$ and $y_i \notin \mathbf{X}$, the network is mathematically required to discover non-linear credit risk representations from the joint interaction of accounting fundamentals and multi-hop counterparty network topology. $\blacksquare$

---

### 2.3 The 22 Non-Leaking Node Features

Grounded in the hybrid methodology of **Mojdehi, Amiri, and Haddadi (IEEE Access, 2025)**, the node feature matrix $\mathbf{X} \in \mathbb{R}^{116 \times 22}$ integrates 14 continuous USD/ratio/centrality predictors (incl. `upstream_pagerank` & `upstream_eigenvector_centrality`) with 8 missingness-aware `0/1` flags:

| Dimension | Variable Name | Category | Mathematical Definition & Economic Significance | Methodological Origin |
|:---:|---|---|---|---|
| $x_{i,1}$ | `revenue` | Scale | Signed-`log1p` annual corporate top-line revenue (USD). Operating scale buffer. | Corporate Scale Baseline |
| $x_{i,2}$ | `total_debt` | Leverage | Signed-`log1p` total contractual financial debt (USD). Absolute solvency claim. | Balance Sheet Solvency |
| $x_{i,3}$ | `market_cap` | Valuation | Signed-`log1p` equity market capitalization (USD). Market-implied solvency cushion. | Equity Buffer (Merton, 1974) |
| $x_{i,4}$ | `current_ratio` | Liquidity | $\frac{\text{Current Assets}_i}{\text{Current Liabilities}_i}$; immediate working capital coverage. | Working Capital Coverage |
| $x_{i,5}$ | `debt_to_equity` | Solvency | $\frac{\text{Total Debt}_i}{\text{Total Equity}_i}$; financial leverage risk multiplier. | Leverage Benchmark |
| $x_{i,6}$ | `profit_margin` | Profitability | $\frac{\text{Net Income}_i}{\text{Revenue}_i}$; bottom-line efficiency and operational margin. | Operating Efficiency |
| $x_{i,7}$ | `revenue_growth` | Performance | $\frac{\text{Revenue}_{i, t} - \text{Revenue}_{i, t-1}}{\text{Revenue}_{i, t-1}}$; sales expansion and demand stability. | Growth Trajectory |
| $x_{i,8}$ | `roa` | Efficiency | $\frac{\text{Net Income}_i}{\text{Total Assets}_i}$; asset productivity independent of financing structure. | Asset Productivity |
| $x_{i,9}$ | `betweenness_centrality` | Topology | $C_B(v_i) = \sum_{s \neq i \neq t} \frac{\sigma_{st}(v_i)}{\sigma_{st}}$; supply chain chokepoint intensity. | Mojdehi et al. (IEEE Access, 2025) |
| $x_{i,10}$ | `eigenvector_centrality` | Topology | $\mathbf{A}^T \mathbf{x} = \lambda_{\max} \mathbf{x}$; connectivity to major core industrial clusters. | Mojdehi et al. (IEEE Access, 2025) |
| $x_{i,11}$ | `pagerank` | Topology | $P(v_i) = \frac{1-d}{N} + d \sum_{j \in \mathcal{N}^{\text{in}}(i)} \frac{P(v_j)}{d_j^{\text{out}}}$; recursive prestige / importance. | Mojdehi et al. (IEEE Access, 2025) |
| $x_{i,12}$ | `upstream_pagerank` | Topology | Weighted PageRank computed on `G.reverse()` highlighting upstream Tier-2 bottlenecks. | Battiston et al. (2012) |
| $x_{i,13}$ | `upstream_eigenvector_centrality` | Topology | Weighted eigenvector centrality on `G.reverse()` measuring upstream structural reach. | Battiston et al. (2012) |
| $x_{i,14}$ | `clustering_coefficient` | Topology | $C_i = \frac{2 e_i}{k_i(k_i - 1)}$; local supplier redundancy and mutual dependency density. | Mojdehi et al. (IEEE Access, 2025) |
| $x_{i,15\text{–}22}$ | `*_imputed` (`8` flags) | Missingness | Binary `0/1` missingness indicators across the 8 financial ratios (unscaled). | Institutional Credit Practice |

#### Preprocessing & Normalization
The 14 continuous features are standardized strictly inside each training fold of the shared **5-fold `StratifiedGroupKFold`** splits ($N = 116$, clustered by controlling corporate ownership), leaving the 8 binary `*_imputed` flags unscaled:
$$\tilde{x}_{i, k} = \frac{x_{i, k} - \mu_{k, \text{train}}}{\sigma_{k, \text{train}} + \epsilon}, \quad \epsilon = 10^{-8}$$

---

### 2.4 Contagion Transmission Weight ($w_{ij}$) & Temporal Decay
Synthesizing the multi-relational enterprise edge weighting of **Liu (ACM AIDF, 2025)** with heuristic exponential recency decay relative to the 2025 reference year, the continuous edge weight $w_{ij} \in (0, 1]$ represents normalized contagion capacity across commercial link $(v_i, v_j)$:
$$C^*_{ij} = \frac{\ln(1 + C_{ij})}{\max_{(u,v)} \ln(1 + C_{uv})} \in [0, 1]$$
$$S_{ij} = \text{confidence}_{ij} + 1.0 \times \left(\frac{\text{Ownership}_{ij}}{100.0}\right) + 0.5 \times C^*_{ij}$$
$$\tilde{S}_{ij} = S_{ij} \times \exp\left(-0.20 \times (2025 - \text{year}_{ij})\right)$$
$$w_{ij} = \frac{\tilde{S}_{ij}}{\max_{(u,v)}(\tilde{S}_{uv})} \in (0, 1]$$

- **Logarithmic Compression:** Prevents multi-billion dollar OEM contracts from numerically overwhelming smaller critical component links.
- **Heuristic Exponential Recency Decay:** $\exp(-0.20 \times \Delta t)$ around reference year $2025$ discounts older relationship disclosures (max-normalized rather than min-max subtracted so active 2018 semiconductor links retain $w_{ij} > 0.11$).

---

### 2.5 Graph Convolutional Network Formulation
Let $\mathbf{A} \in \mathbb{R}^{N \times N}$ be the weighted adjacency matrix ($A_{ij} = w_{ij}$). Spectral graph convolution filters a graph signal $\mathbf{x} \in \mathbb{R}^N$ via the normalized graph Laplacian $\mathbf{L} = \mathbf{I}_N - \mathbf{D}^{-1/2} \mathbf{A} \mathbf{D}^{-1/2} = \mathbf{U} \mathbf{\Lambda} \mathbf{U}^T$.

Following Kipf and Welling's (2017) first-order Chebyshev approximation:
$$g_\theta \star \mathbf{x} \approx \theta \left( \mathbf{\tilde{D}}^{-\frac{1}{2}} \mathbf{\tilde{A}} \mathbf{\tilde{D}}^{-\frac{1}{2}} \right) \mathbf{x}$$
where $\mathbf{\tilde{A}} = \mathbf{A} + \mathbf{I}_N$ introduces self-loops and $\mathbf{\tilde{D}}_{ii} = \sum_j \tilde{A}_{ij}$.

**Lemma (Spectral Stability of Renormalized Adjacency):**  
All eigenvalues of the renormalized convolution operator $\mathbf{\tilde{P}} = \mathbf{\tilde{D}}^{-1/2} \mathbf{\tilde{A}} \mathbf{\tilde{D}}^{-1/2}$ satisfy:
$$\lambda_i(\mathbf{\tilde{P}}) \in (-1, 1], \quad \forall i \in \{1, \dots, N\}$$
*Significance:* This bounded spectrum prevents exploding or vanishing activations when stacking graph convolutional layers, guaranteeing numerical stability during multi-hop shock propagation.

---

### 2.6 Layer-by-Layer Forward Pass of `SupplyChainRGCN`
Implemented in `model/gnn_model.py`:
$$\mathbf{H}^{(0)} = \mathbf{X} \in \mathbb{R}^{116 \times 22}$$
$$\mathbf{H}^{(1)} = \operatorname{ReLU}\!\left(\operatorname{LayerNorm}(\mathbf{H}^{(0)} \mathbf{W}_{\text{in}} + \mathbf{b}_{\text{in}})\right) \in \mathbb{R}^{116 \times 64}$$
$$\mathbf{H}^{(2)} = \operatorname{ReLU}\!\left(\operatorname{RGCNConv}_1(\mathbf{H}^{(1)}, \mathcal{E}, \mathbf{r})\right) \in \mathbb{R}^{116 \times 64}$$
$$\mathbf{H}^{(3)} = \text{Dropout}_{p=0.4}\left(\mathbf{H}^{(2)}\right)$$
$$\mathbf{H}^{(4)} = \operatorname{ReLU}\!\left(\operatorname{RGCNConv}_2(\mathbf{H}^{(3)}, \mathcal{E}, \mathbf{r}) + \mathbf{H}^{(1)}\mathbf{W}_{\text{skip}}\right) \in \mathbb{R}^{116 \times 32}$$
$$\mathbf{Z} = \mathbf{H}^{(4)} \mathbf{W}_{\text{out}} + \mathbf{b}_{\text{out}} \in \mathbb{R}^{116 \times 2}$$
$$\log \hat{\mathbf{P}}_i = \log \operatorname{softmax}(\mathbf{Z}_i) = \left[ \ln\frac{\exp(Z_{i,0})}{\sum_{c=0}^1 \exp(Z_{i,c})}, \; \ln\frac{\exp(Z_{i,1})}{\sum_{c=0}^1 \exp(Z_{i,c})} \right]$$

The calibrated **Probability of Default ($\text{PD}_i$)** is extracted via:
$$\text{PD}_i = \exp(\log \hat{P}_{i, 1}) = \frac{\exp(Z_{i,1})}{\exp(Z_{i,0}) + \exp(Z_{i,1})} \in (0, 1)$$

---

### 2.7 Inverse Class Weighting & Loss Optimization
In the empirical consolidated obligor sample ($N=116$, Modified EV-Altman Z $\le 1.81$ + Marelli Ch. 11 override yielding $N_1 = 21$, $\tau_{\text{empirical}} = 18.10\%$):
$$N_1 = 21 \quad (18.10\% \text{ distressed}), \quad N_0 = 95 \quad (81.90\% \text{ healthy})$$
Unweighted cross-entropy under-predicts minority distress. Per fold, inverse class weights are computed strictly over $\mathcal{V}_{\text{train}}$ (zero test leakage), trained with AdamW ($\eta = 3\times 10^{-3}$, weight decay $10^{-2}$, early stopping on inner validation split), and calibrated via out-of-fold Platt/Temperature scaling ($T = 2.088$, $B = -1.046$) + King–Zeng (2001) prior shift onto $\tau_{\text{ttc}} = 2.0\%$.

---

## 3. Contagion Simulation Mechanics & Basel Expected Loss

### 3.1 Shock Protocol 1: Node Removal (SCR-NR)
The **Supply Chain Resilience — Node Removal (SCR-NR)** operator models catastrophic corporate insolvency and liquidation of obligor $v_k \in \mathcal{V}$:
$$\mathcal{T}_{\text{NR}}(v_k): \mathcal{G} \to \mathcal{G}'_k = (\mathcal{V}, \mathcal{E}'_k, \mathbf{X}'_k, \mathbf{W}'_k)$$
1. **Edge Incineration:** $\mathcal{E}'_k = \mathcal{E} \setminus \{ (u, v) \in \mathcal{E} \mid u = v_k \lor v = v_k \}$
2. **Feature Annihilation:** $\mathbf{x}'_i = \begin{cases} \mathbf{0} & \text{if } i = k \\ \mathbf{x}_i & \text{if } i \neq k \end{cases}$

---

### 3.2 Shock Protocol 2: Edge Removal (SCR-ER)
The **Supply Chain Resilience — Edge Removal (SCR-ER)** operator models bilateral trade contract cancellation, credit freeze, or export embargo between supplier $v_s$ and buyer $v_t$:
$$\mathcal{T}_{\text{ER}}(v_s, v_t): \mathcal{G} \to \mathcal{G}'_{st} = (\mathcal{V}, \mathcal{E}'_{st}, \mathbf{X}, \mathbf{W}'_{st})$$
$$\mathcal{E}'_{st} = \mathcal{E} \setminus \{(v_s, v_t)\}$$
leaving node features $\mathbf{X}$ unaltered.

---

### 3.3 Regulatory Basel F-IRB Credit Risk Metrics
Under the Basel Foundation Internal Ratings-Based (F-IRB) framework:
- **Exposure at Default (EAD):** 55-day DSO trade receivables turnover proxy (~15.07% of annual USD revenue):
  $$\text{EAD}_i = \frac{55}{365} \times \text{Revenue}_i \approx 0.150685 \times \text{Revenue}_i$$
- **Loss Given Default (LGD):** BCBS d424 (Dec 2017) corporate F-IRB senior unsecured benchmark:
  $$\text{LGD} = 0.40 \quad (40\% \text{ loss severity, } 60\% \text{ recovery rate})$$
- **Baseline Expected Loss (EL):**
  $$\text{EL}_i = \text{PD}_{\text{ttc},i} \times \text{LGD} \times \text{EAD}_i = \text{PD}_{\text{ttc},i} \times 0.40 \times \left(\frac{55}{365} \cdot \text{Revenue}_i\right)$$

---

### 3.4 Systemic Risk Contribution (SRC)
Baseline default probabilities $\mathbf{PD}$ are produced by the calibrated `SupplyChainRGCN` model. When a shock is applied ($\mathcal{G}'$), structural distress states $h_i \in [0, 1]$ propagate across up to 6 hops via the decoupled monotonic **DebtRank** kernel (`propagate_debtrank` in `simulation/stress_test.py`) incorporating physical supply redundancy, Jacobson–von Schedvin AR write-downs, and ownership impairment, yielding strictly non-decreasing shocked probabilities $\mathbf{PD}'$ ($\Delta \text{PD}_i = \text{PD}'_i - \text{PD}_i \ge 0$). For each surviving obligor $v_i \in \mathcal{V} \setminus \{v_k\}$:
$$\Delta \text{PD}_i = \text{PD}'_i - \text{PD}_i \ge 0$$
$$\Delta \text{EL}_i = \Delta \text{PD}_i \times \text{LGD} \times \text{EAD}_i = \Delta \text{PD}_i \times 0.40 \times \left(\frac{55}{365} \cdot \text{Revenue}_i\right)$$

$$\boxed{\text{SRC}(v_k) = \sum_{i \in \mathcal{V} \setminus \{v_k\}} \Delta \text{EL}_i = \sum_{i \in \mathcal{V} \setminus \{v_k\}} \max(0, \; \text{PD}'_i - \text{PD}_i) \times 0.40 \times \left(\frac{55}{365} \cdot \text{Revenue}_i\right)}$$

#### Critical Theoretical Properties
1. **Strict Exclusion of Defaulted Obligor:** The shocked firm $v_k$ is strictly omitted from the summation. Including $v_k$ would incorporate its own direct default loss $(\Delta \text{EL}_k)$, conflating direct default loss with downstream network contagion.
2. **Topological Contagion Invariance of Isolated Scoring Models:**  
   For any isolated classifier $f_{\text{iso}}(\mathbf{x}_i)$ (e.g., standalone Logistic Regression, standalone Altman Z):
   $$\Delta \text{PD}_i^{\text{iso}} = f_{\text{iso}}(\mathbf{x}_i) - f_{\text{iso}}(\mathbf{x}_i) \equiv 0 \implies \text{SRC}_{\text{iso}}(v_k) \equiv \$0.00, \quad \forall v_k \in \mathcal{V}$$
   Isolated models are **structurally incapable of capturing systemic risk**, producing \$0 contagion in all stress tests.

---

## 4. Empirical Discoveries & Benchmark Results

### 4.1 5-Fold StratifiedGroupKFold Out-of-Fold Benchmarks ($N=116$, $N_+=21$)

| Model Architecture | Features / Topology | ROC-AUC | PR-AUC | F1 (at $0.5$) | Brier Score | ECE | Mean $P_{\text{distress}}$ |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **LogisticRegression (OOF)** | 22 Features (No Message Passing) | **0.8812** | **0.8135** | **0.7500** | **0.0654** | 0.0583 | 0.1878 |
| **FeatureOnlyMLP (OOF)** | 22 Features (No Message Passing) | 0.8657 | 0.6637 | 0.6154 | 0.0943 | 0.0565 | 0.1858 |
| **SupplyChainRGCN (Selected)** | 22 Features + 6 Edge Types (R-GCN) | 0.8346 | 0.6864 | 0.5714 | 0.0960 | **0.0298** | 0.1778 |
| **SupplyChainGNN (OOF)** | 22 Features + Weighted GCN | 0.8296 | 0.7011 | 0.6286 | 0.0920 | 0.0570 | 0.1781 |

*Key scientific finding:* Because static Altman distress labels reflect own-entity leverage and profitability ratios at $N=116$, linear classification (`LogisticRegression`) achieves top static classification discrimination (`ROC-AUC = 0.8812`), while relational message passing (`SupplyChainRGCN`, `ECE = 0.0298`) coupled with monotonic **DebtRank** structural propagation governs network contagion without static-pass sign inversions.

---

### 4.2 Empirical Systemic Contagion Findings (SCR-NR — USD Float64, LGD = 0.40)

| Company Name | Role / Tier | USD Revenue | Calibrated $\text{PD}_{\text{ttc}}$ | $P_{\text{distress}}$ | Systemic Loss ($\text{SRC}$) | Peak Counterparty $\Delta\text{PD}$ |
|---|---|---:|:---:|:---:|---:|---|
| **Robert Bosch** | Tier-1 Modules | \$102.86B | 0.14\% | 1.52\% | **\$6.690B** | +5.14\% (Samsung) |
| **BASF** | Tier-2 Chemicals | \$67.43B | 1.06\% | 10.44\% | **\$6.636B** | +5.91\% (Samsung) |
| **Continental AG** | Tier-1 Tires/ADAS | \$22.24B | 1.98\% | 17.98\% | **\$6.579B** | +5.00\% (Samsung) |
| **Ford Motor** | Global OEM | \$187.27B | 32.80\% | 84.10\% | **\$6.486B** | +4.47\% (Nvidia) |
| **TSMC** | Tier-2 Silicon | \$122.33B | 0.37\% | 3.86\% | **\$6.465B** | +15.08\% (Nvidia) |
| **Volkswagen Group** | Global OEM | \$363.86B | 18.19\% | 70.66\% | **\$5.647B** | +23.32\% (Porsche AG) |
| **Samsung Electronics** | Tier-2 Chips/Cells | \$234.95B | 0.07\% | 0.71\% | **\$4.916B** | +2.36\% (Toyota) |
| **Toyota Motor** | Global OEM | \$337.03B | 12.64\% | 61.04\% | **\$4.739B** | +4.39\% (Samsung) |
| **BMW Group** | Global OEM | \$142.61B | 18.28\% | 70.79\% | **\$3.693B** | +4.75\% (Samsung) |
| **SQM** | Tier-3 Lithium | \$4.58B | 0.47\% | 4.87\% | **\$2.501B** | +4.99\% (Samsung) |
| **Marelli** | Tier-1 (Ch.11 2025) | \$11.60B | 6.04\% | 41.03\% | **\$1.062B** | +1.47\% (Toyota) |
| **Polestar** | EV OEM | \$2.03B | 13.71\% | 63.24\% | **\$0.323B** | +0.93\% (BYD) |

#### Crucial Insights
1. **Systemic Tier-1 & Upstream Silicon Criticality:** Robert Bosch (\$6.69B), BASF (\$6.64B), Continental AG (\$6.58B), and TSMC (\$6.47B, +15.08\% on Nvidia) dominate portfolio contagion regardless of standalone investment-grade PD.
2. **Upstream Lithium Multiplier:** SQM (with only \$4.58B annual revenue) imposes **\$2.501B** in network expected loss (~55\% of its annual sales) via battery electrolyte dependencies.
3. **Strict Monotonicity & Upstream AR/Equity Propagation:** Zero counterparties exhibit negative $\Delta \text{PD}$ (`min(delta_pd) >= 0.0`), and distressed EV buyer Polestar induces **\$0.323B (\$323M)** upstream contagion onto equity holders and suppliers.

---

### 4.3 Bilateral Contract Severance (SCR-ER)

| Supplier Source ($v_s$) | Customer Target ($v_t$) | Relationship Type | Weight $w_{st}$ | Systemic Loss ($\text{SRC}$) |
|---|---|---|:---:|:---:|
| TSMC | Nvidia Corp | `tier2_supplier_semiconductor` | 0.576 | **\$4.758B** |
| SQM | Samsung Electronics | `trade_credit` | 0.738 | **\$3.671B** |
| JTEKT | Volkswagen Group | `trade_credit` | 0.824 | **\$2.907B** |
| Porsche Automobil Holding SE | Volkswagen Group | `ownership` | 0.862 | **\$2.863B** |
| LG Energy Solution | Volkswagen Group | `trade_credit` | 0.781 | **\$2.738B** |
| Robert Bosch | Volkswagen Group | `trade_credit` | 0.782 | **\$2.723B** |
| Mahindra & Mahindra | Pininfarina | `ownership` | 0.994 | **\$0.003B** |
| Ford Motor | Solid Power | `ownership` | 0.544 | **\$0.000B** |

---

## 5. Assumptions, Sensitivity Analysis & Limitations

### 5.1 Core Modeling Assumptions
1. **Basel III BCBS d424 Parameter ($\text{LGD} = 0.40$):**
   - *Assumption:* Senior unsecured non-financial corporate recovery rates are set to 60\% ($\text{LGD} = 0.40$) per BCBS (2017).
   - *Sensitivity:* Under macro liquidity freeze, realized LGD can expand toward $0.55 - 0.70$, scaling systemic losses proportionally.
2. **Receivables Turnover EAD Proxy ($\text{EAD} = \frac{55}{365} \times \text{Revenue} \approx 0.150685 \times \text{Revenue}$):**
   - *Assumption:* Approximates 55 days of B2B trade receivables turnover across consolidated USD legal obligors.
3. **Structural DebtRank Contagion + Modified EV-Altman Z Supervision:**
   - *Limitation:* Direct balance-sheet retained earnings and book assets are unavailable in yfinance screening extracts, so `Modified EV-Altman Z` ($TA = TD + MC$) reflects consolidated captive-finance OEM debt (classifying high-leverage profitable OEMs with $Z \le 1.81$), reconciled via King & Zeng (2001) prior shifting onto a $\tau_{\text{ttc}} = 2.0\%$ historical default benchmark.

---

### 5.2 Methodological Limitations & Defensive Mitigations

| Limitation | Root Cause | SCNCC Defensive Mitigation Strategy |
|---|---|---|
| **Private Subsidiary Opacity** | Private entities (e.g., Bosch GmbH) do not publish SEC 10-K filings. | Consolidated parent imputation heuristics, segmental disclosures, and robust missing value badges (`safe_float` parser). |
| **Missing Reporting Lines** | Inconsistent disclosures for interest coverage across foreign entities. | Defensive feature pruning: `interest_coverage` explicitly excluded from $\mathbf{X}$ to prevent biased zero-imputation. |
| **Relational Message Passing** | Homogeneous GCN ignores edge channel semantics (supply vs. trade credit vs. equity). | Implemented 6-relation `SupplyChainRGCN` (`RGCNConv`) with `w_ij`-weighted DebtRank propagation; Graph Attention (GAT) remains a planned future upgrade. |
| **Static Network Snapshot** | Supply contracts represent a consolidated multi-year snapshot. | Exponential decay factor $\exp(-0.20 \times \Delta t)$ systematically penalizes aged relationship disclosures. |

---

### 5.3 Regulatory & Accounting Alignment
- **Basel Pillar 2 ICAAP (Internal Capital Adequacy Assessment Process):** SCNCC provides an empirical metric ($\text{SRC}$) for Pillar 2 economic capital buffers against supplier network concentration risk.
- **IFRS 9 / CECL Stage 2 Staging:** A simulated counterparty deterioration $\Delta \text{PD} > 0.05$ provides quantitative justification for migrating exposures from Stage 1 (12-month expected loss) to Stage 2 (lifetime expected loss) under Significant Increase in Credit Risk (SICR) guidelines.

---

## 6. Conclusion & Strategic Takeaways

1. **Industrial Credit Risk is Non-Local:** Corporate solvency is governed by supply chain graph topology rather than isolated balance sheet ratios alone.
2. **Leakage-Free Architecture is Mandatory:** Excluding the target label and Altman Z-score from input features is mathematically required to force true structural learning.
3. **Upstream Bottlenecks Dominate Systemic Risk:** Small specialized component producers (semiconductors, battery minerals) generate massive systemic losses (\$2.50B–\$6.69B across top bottlenecks), whereas single-source exposure concentration amplifies portfolio Expected Loss far beyond standalone obligor scale.
4. **Supplier Redundancy Buffers Contagion:** Multi-sourcing critical components (as demonstrated by Tesla's battery contracts) provides proven topological immunization against counterparty default.

---

## 7. Academic Citations & Literature References

### 7.1 Primary Empirical Literature & Framework Origins

1. **Mojdehi, K. F., Amiri, B., & Haddadi, A. (2025).** *A Novel Hybrid Model for Credit Risk Assessment of Supply Chain Finance Based on Topological Data Analysis and Graph Neural Network.* **IEEE Access**, vol. 13, pp. 13101–13127. [doi:10.1109/ACCESS.2025.3528373](https://doi.org/10.1109/ACCESS.2025.3528373)

2. **Liu, K. (2025).** *Construction of Enterprise Credit Risk Assessment Model Driven by Graph Neural Network.* In **Proceedings of the 2025 International Conference on Artificial Intelligence and Digital Finance (AIDF 2025)**, Chengdu, China, ACM, pp. 80–85. [doi:10.1145/3764727.3764741](https://doi.org/10.1145/3764727.3764741)

3. **Geng, X., Han, B., Yang, D., & Zhao, J. (2024).** *Credit risk contagion of supply chain finance: An empirical analysis of supply chain listed companies.* **PLoS ONE**, vol. 19, no. 8, p. e0306724. [doi:10.1371/journal.pone.0306724](https://doi.org/10.1371/journal.pone.0306724)

### 7.2 Foundational Financial, Calibration & Contagion Literature

4. **Battiston, S., Puliga, M., Kaushik, R., Tasca, P., & Caldarelli, G. (2012).** *DebtRank: Too Central to Fail? Financial Networks, the FED and Systemic Risk.* **Scientific Reports**, vol. 2, 541.
   - *Framework Taken:* Monotonic iterative DebtRank distress propagation eliminating static GNN sign inversions.

5. **Jacobson, T., & von Schedvin, E. (2015).** *Trade Credit and the Propagation of Corporate Failure: An Empirical Analysis.* **Econometrica**, vol. 83, no. 4, pp. 1315–1371.
   - *Framework Taken:* Empirical upstream receivables loss transmission upon downstream customer insolvency.

6. **Altman, E. I. (1968).** *Financial ratios, discriminant analysis and the prediction of corporate bankruptcy.* **The Journal of Finance**, vol. 23, no. 4, pp. 589–609. [doi:10.1111/j.1540-6261.1968.tb00843.x](https://doi.org/10.1111/j.1540-6261.1968.tb00843.x)
   - *Framework Taken:* Modified EV-Altman Z proxy distress threshold ($Z \le 1.81$) complemented by court-verified bankruptcy overrides.

7. **Basel Committee on Banking Supervision (2017).** *Basel III: Finalising post-crisis reforms (BCBS d424).* Bank for International Settlements (BIS).
   - *Framework Taken:* Corporate Foundation IRB Loss Given Default ($\text{LGD} = 0.40$), 55-day DSO receivables Exposure at Default proxy ($\text{EAD} = \frac{55}{365} \times \text{Revenue}$), and Expected Loss ($\text{EL} = \text{PD}_{\text{ttc}} \times \text{LGD} \times \text{EAD}$).

8. **Schlichtkrull, M. et al. (2018)** (R-GCN), **King, G., & Zeng, L. (2001)** (*Political Analysis*), **Guo, C. et al. (2017)** (*ICML* Temperature Scaling), & **Barrot, J.-N., & Sauvagnat, J. (2016)** (*QJE*).

9. **Eisenberg, L., & Noe, T. H. (2001).** *Systemic risk in financial systems.* **Management Science**, vol. 47, no. 2, pp. 236–249. [doi:10.1287/mnsc.47.2.236.9835](https://doi.org/10.1287/mnsc.47.2.236.9835)

10. **Acemoglu, D., Ozdaglar, A., & Tahbaz-Salehi, A. (2015).** *Systemic risk and stability in financial networks.* **American Economic Review**, vol. 105, no. 2, pp. 564–608.

### 7.3 Theoretical Comparison Synthesis

| Dimension | Mojdehi et al. (2025) | Liu (2025) | Geng et al. (2024) | SCNCC Framework (Ours) |
|---|---|---|---|---|
| **Target Sector** | Energy SCF / SMEs | 800 Listed Auto Enterprises | Listed Supply Chain Firms | Global Multi-Tier Automotive Ecosystem |
| **Network Scale** | Regional SME Graph | 800 Nodes | Listed Corporate Pairs | **116 Legal Obligors, 1,067 Typed Edges** |
| **Edge Semantics** | Proximity / Distance Graph | Multi-Relational (Supply, Equity) | Bilateral Trade Credit Links | Physical Supply, Trade Credit, Ownership (6 Channels) |
| **Weighting Method** | Topological Adjacency | Attention Coefficients | Coupled Jump Intensity | Max-Normalized Recency Decay around 2025 |
| **Predictor Set** | Accounting + TDA/Centralities | 20 Accounting Ratios | Micro Ratios + Macro Factors | **22 Features** (14 Continuous USD + Centralities + 8 Imputed Flags) |
| **Model Architecture**| BallMapper + GNN Hybrid | Graph Attention (GAT)| Cox-Copula | Relational GCN (`RGCNConv`) + Monotonic DebtRank |
| **Stress Testing** | None (Static Classification) | None (Static Classification) | Dynamic Hazard Rate Jumps | Dynamic SCR-NR (Node Default) & SCR-ER (Edge Severance) |
| **Regulatory Metrics**| Accuracy / F1-Score | Weighted F1 / AUC-ROC | Contagion Probability | Basel III BCBS d424 Expected Loss ($\Delta \text{EL}$, $\text{LGD}=0.40$) |
