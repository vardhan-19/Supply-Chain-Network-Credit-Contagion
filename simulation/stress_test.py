"""
simulation/stress_test.py
=========================
Calibrated Baseline PD Inference & Monotonic DebtRank Contagion Simulator.

Combines calibrated model baseline probabilities with an IEEE-754 float64
iterative multi-channel contagion engine:
  1. Baseline Default Probability Estimation:
       Uses Platt scaling -> King-Zeng TTC 1Y PD when trained weights and matching
       metadata exist (falling back cleanly to `exp(model(...))[:, 1]` for custom models).
  2. Multi-Channel Directed Contagion (Battiston et al. 2012 DebtRank):
       - Physical Supply Disruption (Barrot & Sauvagnat 2016; Carvalho 2021):
         Downstream customer receives disruption scaled by edge weight w_ji,
         tier criticality, and supplier redundancy 1 / sqrt(n_suppliers(customer)).
       - Trade Credit & Receivables Distress (Jacobson & von Schedvin 2015):
         Upstream supplier/creditor absorbs accounts-receivable write-offs upon
         downstream debtor default across explicit credit exposure and 55-day DSO flow.
       - Equity & Ownership Impairment:
         Downstream funding shock parent -> affiliate and upstream equity impairment.
  3. Strict Monotonicity:
       Cumulative distress updates h_i in [0, 1] ensure post_pd_i >= base_pd_i
       (delta_pd >= 0.0 across all counterparties).
"""

import json
from pathlib import Path
import numpy as np
import torch

from model.gnn_dataset import EDGE_TYPE_ORDER, apply_saved_scaler
from model.calibration import predict_platt_temperature, king_zeng_prior_shift
from simulation.shock import apply_node_shock, apply_edge_shock
from simulation.risk_metrics import BASEL_LGD_CORPORATE, EAD_TURNOVER_FACTOR, calculate_systemic_risk

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METADATA_PATH = PROJECT_ROOT / "model" / "weights" / "model_metadata.json"

SUPPLY_BETA = {
    "tier2_supplier_semiconductor": 0.42,
    "tier2_supplier_battery": 0.38,
    "raw_material_supplier": 0.32,
    "tier1_supplier": 0.28,
}
PHYSICAL_SUPPLY_TYPES = set(SUPPLY_BETA.keys())
DEBTRANK_MAX_HOPS = 6
DEBTRANK_DAMPING = 0.85
LOSS_TRANSMISSION_SCALE = 0.70  # Scales structural h_i into residual default-probability uplift


def _load_matching_metadata(model, data, metadata_path: Path | None = None) -> dict | None:
    """Return model_metadata.json dict only if architecture & dimensions match the passed model."""
    p = metadata_path or DEFAULT_METADATA_PATH
    if not p.exists():
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if type(model).__name__ != meta.get("best_architecture"):
            return None
        if int(data.x.shape[1]) != int(meta.get("num_features", -1)):
            return None
        return meta
    except Exception:
        return None


def compute_baseline_pds(model, data, use_ttc: bool = True, metadata: dict | None = None) -> tuple[np.ndarray, dict]:
    """
    Compute baseline default probabilities cleanly in float64.
    Returns (pds_float64, calibration_info_dict).
    """
    meta = metadata or _load_matching_metadata(model, data)
    edge_type = getattr(data, "edge_type", None)

    model.eval()
    if meta is not None and hasattr(model, "forward_logits") and hasattr(data, "x_unscaled"):
        x_scaled = apply_saved_scaler(data.x_unscaled, meta["scaler_mean"], meta["scaler_scale"])
        x_t = torch.tensor(x_scaled, dtype=torch.float32)
        with torch.no_grad():
            logits = model.forward_logits(x_t, data.edge_index, data.edge_attr, edge_type)
            margins = (logits[:, 1] - logits[:, 0]).cpu().numpy().astype(np.float64)
        p_distress = predict_platt_temperature(margins, meta["calibrator_T"], meta["calibrator_B"])
        pd_ttc = king_zeng_prior_shift(p_distress, meta["tau_empirical"], meta["tau_ttc"])
        selected = pd_ttc if use_ttc else p_distress
        info = {
            "pd_scale": "ttc_1y_pd" if use_ttc else "calibrated_proxy_distress",
            "p_distress": p_distress,
            "pd_ttc": pd_ttc,
            "tau_empirical": meta["tau_empirical"],
            "tau_ttc": meta["tau_ttc"],
        }
        return selected.astype(np.float64), info

    # Fallback path for unit tests or custom PyTorch models without metadata sidecar
    with torch.no_grad():
        try:
            out = model(data.x, data.edge_index, data.edge_attr, edge_type)
        except TypeError:
            out = model(data.x, data.edge_index, data.edge_attr)
        probs = torch.exp(out)[:, 1].cpu().numpy().astype(np.float64)
    probs = np.clip(probs, 0.0, 1.0)
    return probs, {"pd_scale": "model_raw_prob"}


def _build_transmission_matrix(data) -> np.ndarray:
    """
    Construct weighted N x N directed contagion matrix M where M[i, j] gives
    the marginal distress transmitted to target i per unit distress increment of j.
    Row sums represent aggregate incoming sensitivity, damped per edge type & redundancy.
    """
    n = int(data.num_nodes)
    M = np.zeros((n, n), dtype=np.float64)

    src = data.edge_index[0].cpu().numpy()
    tgt = data.edge_index[1].cpu().numpy()
    w = (
        data.edge_attr.view(-1).cpu().numpy().astype(np.float64)
        if getattr(data, "edge_attr", None) is not None
        else np.ones(len(src), dtype=np.float64)
    )

    if hasattr(data, "edge_type_names") and len(data.edge_type_names) == len(src):
        rtypes = list(data.edge_type_names)
    elif hasattr(data, "edge_type") and len(data.edge_type) == len(src):
        idx_to_name = {i: name for i, name in enumerate(EDGE_TYPE_ORDER)}
        rtypes = [idx_to_name.get(int(t), "tier1_supplier") for t in data.edge_type.cpu().numpy()]
    else:
        rtypes = ["tier1_supplier"] * len(src)

    revs = (
        data.raw_revenue.cpu().numpy().astype(np.float64)
        if hasattr(data, "raw_revenue")
        else np.full(n, 1e10, dtype=np.float64)
    )
    mcaps = (
        data.raw_market_cap.cpu().numpy().astype(np.float64)
        if hasattr(data, "raw_market_cap")
        else revs
    )
    credits = (
        data.edge_credit_usd.cpu().numpy().astype(np.float64)
        if hasattr(data, "edge_credit_usd")
        else np.zeros(len(src), dtype=np.float64)
    )
    owns = (
        data.edge_ownership_pct.cpu().numpy().astype(np.float64)
        if hasattr(data, "edge_ownership_pct")
        else np.zeros(len(src), dtype=np.float64)
    )

    # Capital buffer per node (market equity / working capital floor $250M)
    cap_buf = np.maximum(mcaps, np.maximum(0.20 * revs, 2.5e8))

    # Count physical incoming suppliers per customer node for redundancy scaling
    n_sup_in = np.zeros(n, dtype=np.float64)
    n_cust_out = np.zeros(n, dtype=np.float64)
    for k in range(len(src)):
        if rtypes[k] in PHYSICAL_SUPPLY_TYPES:
            n_sup_in[tgt[k]] += 1.0
            n_cust_out[src[k]] += 1.0

    for k in range(len(src)):
        u = int(src[k])
        v = int(tgt[k])
        if u == v:
            continue
        wt = float(np.clip(w[k], 0.0, 1.0))
        rt = rtypes[k]

        if rt in PHYSICAL_SUPPLY_TYPES:
            # Downstream supply disruption: u (supplier) -> v (customer), redundancy-scaled
            red_v = 1.0 / np.sqrt(max(1.0, n_sup_in[v]))
            M[v, u] = max(M[v, u], SUPPLY_BETA[rt] * wt * red_v)

            # Upstream customer demand / committed-receivables loss: v (customer) -> u (supplier)
            ar_est = EAD_TURNOVER_FACTOR * (revs[v] / max(1.0, n_sup_in[v]))
            up_loss = min(0.35, 0.25 * wt * (ar_est * BASEL_LGD_CORPORATE / cap_buf[u]) + 0.06 * wt / np.sqrt(max(1.0, n_cust_out[u])))
            M[u, v] = max(M[u, v], up_loss)

        elif rt == "trade_credit":
            # Upstream AR write-off: when debtor v defaults, creditor u absorbs credit loss
            c_usd = float(credits[k]) if credits[k] > 0.0 else (0.05 * min(revs[u], revs[v]))
            ar_ratio = (c_usd * BASEL_LGD_CORPORATE) / cap_buf[u]
            M[u, v] = max(M[u, v], min(0.65, 0.90 * wt * ar_ratio + 0.08 * wt))

            # Downstream liquidity withdrawal: when creditor u fails, debtor v loses revolving credit
            liq_ratio = (c_usd * 0.50) / cap_buf[v]
            M[v, u] = max(M[v, u], min(0.35, 0.40 * wt * liq_ratio + 0.04 * wt))

        elif rt == "ownership":
            pct = float(owns[k]) / 100.0
            if pct <= 0.0:
                pct = 0.20 * wt
            # Downstream parent-to-affiliate funding / guarantee shock
            M[v, u] = max(M[v, u], min(0.75, 0.55 * pct * wt))
            # Upstream affiliate-to-parent equity impairment
            eq_val = pct * cap_buf[v]
            up_eq = min(0.55, 0.65 * wt * (eq_val / cap_buf[u]))
            M[u, v] = max(M[u, v], up_eq)

    # Row-normalize excess cumulative incoming susceptibility below 1.0 to ensure stability
    row_sums = M.sum(axis=1)
    excess = row_sums > 0.95
    if np.any(excess):
        M[excess, :] *= (0.95 / row_sums[excess])[:, None]

    return M


def propagate_debtrank(
    data,
    initial_stress: np.ndarray,
    max_hops: int = DEBTRANK_MAX_HOPS,
    damping: float = DEBTRANK_DAMPING,
) -> np.ndarray:
    """
    Monotonic multi-round DebtRank (Battiston et al., 2012) over M:
      h_i(0) = clip(initial_stress[i], 0, 1), dh_i(0) = h_i(0)
      dh_i(t) = min(1 - h_i(t-1), damping * (M @ dh(t-1))_i)
      h_i(t) = h_i(t-1) + dh_i(t)
    Returns final node distress states h in [0, 1] with strict non-negativity.
    """
    M = _build_transmission_matrix(data)
    h = np.clip(np.asarray(initial_stress, dtype=np.float64), 0.0, 1.0).copy()
    dh = h.copy()

    for _ in range(max_hops):
        incoming = damping * (M @ dh)
        next_dh = np.minimum(1.0 - h, np.maximum(0.0, incoming))
        if float(next_dh.max()) < 1e-9:
            break
        h = h + next_dh
        dh = next_dh

    return np.clip(h, 0.0, 1.0)


def run_stress_test(
    model,
    data,
    target_uuid: str,
    shock_type: str = "node_removal",
    source_uuid: str | None = None,
    use_ttc: bool = True,
    relationship_type: str | None = None,
) -> dict:
    """
    Orchestrate baseline PD calibration, validated shock application,
    monotonic DebtRank structural propagation, and Basel float64 EL aggregation.
    """
    if not hasattr(data, "entity_to_idx"):
        raise ValueError("Data object must have 'entity_to_idx' mapping attached.")
    if target_uuid not in data.entity_to_idx:
        raise ValueError(f"Company ID '{target_uuid}' not found in the dataset.")

    node_idx = data.entity_to_idx[target_uuid]
    baseline_pds, cal_info = compute_baseline_pds(model, data, use_ttc=use_ttc)

    n = int(data.num_nodes)
    initial_stress = np.zeros(n, dtype=np.float64)

    if shock_type == "node_removal":
        # Validate structural removal (bounds check) and initialize h[node_idx] = 1.0
        _ = apply_node_shock(data, node_idx)
        initial_stress[node_idx] = 1.0
        prop_data = data
        excluded_idx = node_idx
    elif shock_type == "edge_removal":
        if source_uuid is None:
            raise ValueError("source_uuid is required for edge_removal shock type.")
        if source_uuid not in data.entity_to_idx:
            raise ValueError(f"Source company ID '{source_uuid}' not found in the dataset.")
        source_idx = data.entity_to_idx[source_uuid]

        # Validate edge existence and extract pre-severance edge characteristics
        _ = apply_edge_shock(data, source_idx, node_idx, relationship_type=relationship_type)
        src_t = data.edge_index[0]
        tgt_t = data.edge_index[1]
        match = (src_t == source_idx) & (tgt_t == node_idx)
        if relationship_type is not None and hasattr(data, "edge_type_names"):
            match = match & torch.tensor(
                [str(nm) == relationship_type for nm in data.edge_type_names], dtype=torch.bool
            )
        idxs = torch.where(match)[0].cpu().numpy()
        w_attr = (
            data.edge_attr.view(-1).cpu().numpy().astype(np.float64)
            if getattr(data, "edge_attr", None) is not None
            else np.ones(len(src_t), dtype=np.float64)
        )
        max_w = float(np.max(w_attr[idxs]))
        n_in_tgt = max(1.0, float((tgt_t == node_idx).sum().item()))

        # Severing directed link (source_idx -> node_idx) imparts bilateral operational disruption on target
        # (and receivables impairment on source if trade_credit), propagating monotonically through M
        initial_stress[node_idx] = min(0.75, 0.55 * max_w / np.sqrt(n_in_tgt) + 0.10 * max_w)
        prop_data = apply_edge_shock(data, source_idx, node_idx, relationship_type=relationship_type)
        excluded_idx = None
    else:
        raise NotImplementedError(f"Shock type '{shock_type}' not implemented.")

    # Propagate monotonic DebtRank contagion states h in [0, 1]
    h_final = propagate_debtrank(prop_data, initial_stress)

    # Strictly monotonic probability update: after_pd >= before_pd everywhere
    shocked_pds = baseline_pds + (1.0 - baseline_pds) * np.clip(LOSS_TRANSMISSION_SCALE * h_final, 0.0, 0.99)
    shocked_pds = np.maximum(baseline_pds, np.clip(shocked_pds, 0.0, 0.9999))
    if shock_type == "node_removal":
        shocked_pds[node_idx] = 1.0

    revs = (
        data.raw_revenue.cpu().numpy().astype(np.float64)
        if hasattr(data, "raw_revenue")
        else np.maximum(0.0, data.x[:, 0].cpu().numpy().astype(np.float64))
    )

    total_systemic_loss_increase, affected_nodes = calculate_systemic_risk(
        baseline_pds,
        shocked_pds,
        revs,
        data.idx_to_entity,
        target_idx=excluded_idx,
        lgd=BASEL_LGD_CORPORATE,
    )

    result = {
        "shocked_company": target_uuid,
        "shock_type": shock_type,
        "pd_scale": cal_info.get("pd_scale", "model_raw_prob"),
        "lgd_benchmark": BASEL_LGD_CORPORATE,
        "dso_days": 55.0,
        "total_systemic_loss_increase": total_systemic_loss_increase,
        "affected_nodes": affected_nodes,
    }
    if shock_type == "edge_removal":
        result["source_company"] = source_uuid
    return result
