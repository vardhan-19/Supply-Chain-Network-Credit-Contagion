"""
simulation/risk_metrics.py
==========================
Institutional credit risk parameters and Basel III Expected Loss formulations.

Constants & precision:
  - DSO_DAYS = 55.0 (~15.07% of annual revenue representing outstanding B2B
    trade receivables turnover; EAD = 0.150685 * Revenue).
  - BASEL_LGD_CORPORATE = 0.40 (BCBS d424 Dec 2017 Foundation IRB senior
    unsecured corporate Loss Given Default).
  - Strict IEEE-754 double precision (`float64`) for all monetary aggregations.
"""

import numpy as np

DSO_DAYS = 55.0
EAD_TURNOVER_FACTOR = DSO_DAYS / 365.0
BASEL_LGD_CORPORATE = 0.40


def calculate_ead(revenue: float, dso_days: float = DSO_DAYS) -> float:
    """
    Convert annual USD revenue into Exposure at Default (EAD) via receivables turnover:
        EAD = (DSO_DAYS / 365.0) * max(0.0, Revenue)
    Default 55-day DSO benchmark equals ~15.07% of annual revenue.
    """
    rev = max(0.0, float(revenue))
    return float(np.float64(rev) * np.float64(dso_days / 365.0))


def calculate_expected_loss(pd: float, ead: float, lgd: float = BASEL_LGD_CORPORATE) -> float:
    """
    Calculate institutional Expected Loss (EL):
        EL = PD * LGD * EAD
    Default senior unsecured corporate benchmark uses BCBS d424 LGD = 0.40.
    """
    return float(np.float64(pd) * np.float64(lgd) * np.float64(ead))


def calculate_systemic_risk(
    baseline_pds,
    shocked_pds,
    revenues,
    idx_to_entity,
    target_idx=None,
    lgd: float = BASEL_LGD_CORPORATE,
) -> tuple[float, list[dict]]:
    """
    Calculate Systemic Risk Contribution (SRC = sum of counterparty EL increases)
    and list affected counterparties using IEEE-754 float64 precision.
    """
    base_arr = np.asarray(baseline_pds, dtype=np.float64)
    shock_arr = np.asarray(shocked_pds, dtype=np.float64)
    rev_arr = np.asarray(revenues, dtype=np.float64)

    total_systemic_loss_increase = np.float64(0.0)
    affected_nodes = []

    num_nodes = len(base_arr)
    for i in range(num_nodes):
        if target_idx is not None and i == target_idx:
            continue

        baseline_pd = float(base_arr[i])
        shocked_pd = float(shock_arr[i])
        revenue = max(0.0, float(rev_arr[i]))

        ead = calculate_ead(revenue)
        baseline_el = calculate_expected_loss(baseline_pd, ead, lgd=lgd)
        shocked_el = calculate_expected_loss(shocked_pd, ead, lgd=lgd)

        el_increase = max(0.0, shocked_el - baseline_el)
        delta_pd = shocked_pd - baseline_pd

        if el_increase > 0.0 or delta_pd > 1e-12:
            total_systemic_loss_increase += np.float64(el_increase)
            affected_nodes.append({
                "company_id": idx_to_entity[i],
                "before_pd": baseline_pd,
                "after_pd": shocked_pd,
                "delta_pd": delta_pd,
                "el_increase": el_increase,
            })

    affected_nodes.sort(key=lambda item: item["el_increase"], reverse=True)
    return float(total_systemic_loss_increase), affected_nodes
