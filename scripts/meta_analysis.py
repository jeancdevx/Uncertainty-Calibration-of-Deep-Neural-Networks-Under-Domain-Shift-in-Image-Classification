#!/usr/bin/env python3
"""
Reproducible Random-Effects Meta-Analysis (DerSimonian-Laird)
Uncertainty Calibration of Deep Neural Networks Under Domain Shift in Image Classification
Authors: Jeancarlo Morales Robles, Walter Manuel Cueva Chavez
Repository: https://github.com/jeancdevx/Uncertainty-Calibration-of-Deep-Neural-Networks-Under-Domain-Shift-in-Image-Classification
"""

import argparse
import os
import numpy as np
import pandas as pd
import openpyxl
from scipy import stats


def load_data(xlsx_path: str):
    """Load QA scores (n=24) and paired shifted ECE extraction (k=21) from v5 workbook."""
    wb = openpyxl.load_workbook(xlsx_path, data_only=False)

    ws_qa = wb["Calidad y Sesgo"]
    qa_rows = []
    for r in range(4, 28):
        eid = ws_qa.cell(r, 1).value
        if not eid:
            continue
        scores = [float(ws_qa.cell(r, c).value) for c in range(3, 11)]
        qa_rows.append({
            "ID": eid,
            "Author": ws_qa.cell(r, 2).value,
            **{f"QA{i+1}": scores[i] for i in range(8)},
            "Total": sum(scores),
            "RoB": ws_qa.cell(r, 13).value,
            "Certainty": ws_qa.cell(r, 14).value,
        })
    df_qa = pd.DataFrame(qa_rows)

    ws_ex = wb["Extraccion Metaanalisis"]
    arch_map = {
        "CNN": "CNN",
        "Vision Transformer (ViT)": "Vision Transformer (ViT)",
        "Híbrida": "Hybrid / Multi-Architecture",
        "Múltiple": "Hybrid / Multi-Architecture",
    }
    shift_map = {
        "Cross-Sensor / Institucional": "Cross-Sensor / Institutional",
        "Natural / Real": "Natural / Real-World",
        "Sintético / Corrupción": "Synthetic / Corruption",
    }
    cal_map = {
        "Post-hoc": "Post-hoc Scaling",
        "Entrenamiento / Regularización": "Train-Time / Regularization",
        "Domain-Aware": "Domain-Aware Alignment / Gating",
        "Bayesiano Aproximado": "Approximate Bayesian / Evidential",
        "Híbrido": "Hybrid Frameworks",
    }

    ex_rows = []
    for r in range(5, 29):
        eid = ws_ex.cell(r, 1).value
        if not eid:
            continue
        ece_b = ws_ex.cell(r, 17).value
        ece_b_sd = ws_ex.cell(r, 18).value
        ece_m = ws_ex.cell(r, 19).value
        ece_m_sd = ws_ex.cell(r, 20).value
        ex_rows.append({
            "ID": eid,
            "Author": ws_ex.cell(r, 2).value,
            "Architecture": arch_map[ws_ex.cell(r, 8).value],
            "Shift_Type": shift_map[ws_ex.cell(r, 12).value],
            "Calibration_Family": cal_map[ws_ex.cell(r, 14).value],
            "ECE_Base": float(ece_b) if ece_b is not None else np.nan,
            "ECE_Base_SD": float(ece_b_sd) if ece_b_sd is not None else np.nan,
            "ECE_Method": float(ece_m) if ece_m is not None else np.nan,
            "ECE_Method_SD": float(ece_m_sd) if ece_m_sd is not None else np.nan,
            "Meta_Eligible": ws_ex.cell(r, 31).value == "Sí",
        })
    df_ex = pd.DataFrame(ex_rows)
    df_ma = df_ex[df_ex["Meta_Eligible"]].copy().reset_index(drop=True)
    df_ma["Delta_ECE"] = df_ma["ECE_Method"] - df_ma["ECE_Base"]

    def paired_se(row):
        if pd.notna(row["ECE_Base_SD"]) and pd.notna(row["ECE_Method_SD"]):
            sb, sm, imputed = row["ECE_Base_SD"], row["ECE_Method_SD"], False
        else:
            sb = max(0.15 * row["ECE_Base"], 0.005)
            sm = max(0.15 * row["ECE_Method"], 0.005)
            imputed = True
        sd_diff = np.sqrt(sb**2 + sm**2 - 2.0 * 0.5 * sb * sm)
        se = max(sd_diff / np.sqrt(5.0), 0.002)
        return pd.Series([se, imputed])

    df_ma[["SE", "SD_Imputed"]] = df_ma.apply(paired_se, axis=1)
    return df_qa, df_ma


def dersimonian_laird(y, se):
    """Fit DerSimonian-Laird random-effects meta-analysis model."""
    y = np.asarray(y, dtype=float)
    se = np.asarray(se, dtype=float)
    v = se**2
    w_fe = 1.0 / v
    mu_fe = np.sum(w_fe * y) / np.sum(w_fe)
    Q = np.sum(w_fe * (y - mu_fe) ** 2)
    k = len(y)
    C = np.sum(w_fe) - np.sum(w_fe**2) / np.sum(w_fe)
    tau2 = max(0.0, (Q - (k - 1)) / C) if k > 1 and C > 0 else 0.0
    I2 = max(0.0, (Q - (k - 1)) / Q * 100.0) if k > 1 and Q > 0 else 0.0
    w_re = 1.0 / (v + tau2)
    mu_re = np.sum(w_re * y) / np.sum(w_re)
    se_re = np.sqrt(1.0 / np.sum(w_re))
    z = mu_re / se_re
    p = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
    if k >= 3:
        t_crit = stats.t.ppf(0.975, k - 2)
        pi_l = mu_re - t_crit * np.sqrt(tau2 + se_re**2)
        pi_u = mu_re + t_crit * np.sqrt(tau2 + se_re**2)
    else:
        pi_l, pi_u = np.nan, np.nan
    return {
        "k": k, "mu": mu_re, "se": se_re,
        "ci_l": mu_re - 1.96 * se_re, "ci_u": mu_re + 1.96 * se_re,
        "z": z, "p": p, "Q": Q, "I2": I2, "tau2": tau2,
        "pi_l": pi_l, "pi_u": pi_u,
    }


def egger_test(y, se):
    """Egger's linear regression test for funnel plot asymmetry."""
    snd = np.asarray(y) / np.asarray(se)
    prec = 1.0 / np.asarray(se)
    n = len(y)
    X = np.column_stack([np.ones(n), prec])
    beta = np.linalg.lstsq(X, snd, rcond=None)[0]
    s2 = np.sum((snd - X @ beta) ** 2) / (n - 2)
    se_int = np.sqrt((s2 * np.linalg.inv(X.T @ X))[0, 0])
    t_val = beta[0] / se_int
    p_val = 2.0 * (1.0 - stats.t.cdf(abs(t_val), n - 2))
    return beta[0], se_int, t_val, p_val


def run_subgroups(df_ma, col):
    rows = []
    for grp, gdf in df_ma.groupby(col):
        r = dersimonian_laird(gdf["Delta_ECE"], gdf["SE"])
        rows.append({"Dimension": col, "Group": grp, **r})
    mus = np.array([r["mu"] for r in rows])
    ws = np.array([1.0 / (r["se"] ** 2) for r in rows])
    mu_all = np.sum(ws * mus) / np.sum(ws)
    Qb = np.sum(ws * (mus - mu_all) ** 2)
    pb = 1.0 - stats.chi2.cdf(Qb, max(len(rows) - 1, 1))
    for r in rows:
        r["Q_between"] = Qb
        r["p_between"] = pb
    return rows, Qb, pb


def main():
    parser = argparse.ArgumentParser(description="Run PRISMA 2020 Random-Effects Meta-Analysis.")
    parser.add_argument("--xlsx", default="data/Prisma_2020_RSL_Calibracion_DomainShift_v5.xlsx")
    parser.add_argument("--out", default="supplementary/meta_analysis_summary.csv")
    args = parser.parse_args()

    df_qa, df_ma = load_data(args.xlsx)
    overall = dersimonian_laird(df_ma["Delta_ECE"], df_ma["SE"])
    sd_only = dersimonian_laird(df_ma.loc[~df_ma["SD_Imputed"], "Delta_ECE"],
                                df_ma.loc[~df_ma["SD_Imputed"], "SE"])
    eg_int, eg_se, eg_t, eg_p = egger_test(df_ma["Delta_ECE"], df_ma["SE"])

    print(f"QA Mean (n={len(df_qa)}): {df_qa['Total'].mean():.2f} +/- {df_qa['Total'].std():.2f}")
    print(f"Overall DL (k={overall['k']}): Delta_ECE = {overall['mu']:.4f} "
          f"[{overall['ci_l']:.4f}, {overall['ci_u']:.4f}], Z = {overall['z']:.2f}, "
          f"p = {overall['p']:.3e}, I2 = {overall['I2']:.1f}%, tau2 = {overall['tau2']:.5f}")
    print(f"95% PI: [{overall['pi_l']:.4f}, {overall['pi_u']:.4f}]")
    print(f"Explicit SD Sensitivity (k={sd_only['k']}): Delta_ECE = {sd_only['mu']:.4f}, p = {sd_only['p']:.4f}")
    print(f"Egger Test: intercept = {eg_int:.3f} (SE = {eg_se:.3f}), t = {eg_t:.3f}, p = {eg_p:.4f}")

    summary_rows = [{"Dimension": "Overall", "Group": "All Studies (DL)", **overall, "Q_between": np.nan, "p_between": np.nan}]
    for col in ["Architecture", "Shift_Type", "Calibration_Family"]:
        srows, qb, pb = run_subgroups(df_ma, col)
        summary_rows.extend(srows)
        print(f"Subgroup {col}: Q_between = {qb:.2f}, p = {pb:.4f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(args.out, index=False)
    print(f"Exported summary table to {args.out}")


if __name__ == "__main__":
    main()
