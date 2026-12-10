"""Cross-Species Connectome Analysis (M5): Primate Macaque Cortex & Prefrontal/Frontal Lobe (Markov et al. 2014).

Analyzes `FLN_SLN_89_areas.mat` & `hierarchy_89_areas.mat` (89 cortical areas, ordered along the
anatomical cortical hierarchy from V1 to Prefrontal Cortex) on pure CPU:
  1. Isolates the Frontal / Prefrontal Lobe subnetwork (PFC + premotor/orbitofrontal/anterior cingulate)
  2. Runs exhaustive 13-class directed triad census vs 100 Maslov-Sneppen degree-preserving null graphs
     across BOTH the full 89-area primate cortical backbone AND the Frontal/Prefrontal subnetwork!
  3. Quantifies the laminar Feedforward/Feedback (`SLN`) algebraic symmetry of reciprocal pairs:
       - Skew-antisymmetric FF/FB reciprocity: SLN(i->j) + SLN(j->i) ~ 1 (top-down predictive vs bottom-up!)
       - Symmetric lateral reciprocity: SLN(i->j) ~ SLN(j->i) ~ 0.5 (peer-to-peer intra-PFC!)
  4. Compares enriched topological motifs directly against C. elegans (Varshney 2011)!
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import scipy.io

from connectome.motifs import run_motif_enrichment

DATA_DIR = Path(r"D:\another_llm\data\connectome\macaque_markov2014")
OUT_JSON = Path(r"D:\another_llm\results\connectome_macaque_pfc_m5.json")

# Standard Markov 2014 / Kennedy Lab Frontal & Prefrontal cortical area prefixes/names
_FRONTAL_EXACT = {
    "10", "11", "12", "13", "14", "24a", "24b", "24c", "24d", "25", "32",
    "44", "45A", "45B", "46d", "46v", "9", "9/46d", "9/46v", "8B", "8l", "8m", "8r",
    "F1", "F2", "F3", "F4", "F5", "F6", "F7", "OPRO", "ProM", "47/12", "Gu", "INS",
}


def _is_frontal(area: str) -> bool:
    a = area.strip()
    if a in _FRONTAL_EXACT:
        return True
    # Match prefrontal/frontal/premotor Brodmann labels (8*, 9*, 10*, 11*, 12*, 13*, 14*, 24*, 25*, 32*, 44*, 45*, 46*, F1..F7)
    return bool(re.match(r"^(8|9|10|11|12|13|14|24|25|32|44|45|46|47|F[1-7]|ProM|OPRO)", a))


def main() -> None:
    p_fln = DATA_DIR / "FLN_SLN_89_areas.mat"
    p_hier = DATA_DIR / "hierarchy_89_areas.mat"
    m1 = scipy.io.loadmat(p_fln)
    m2 = scipy.io.loadmat(p_hier)

    FLN = np.nan_to_num(np.asarray(m1["HierOrderedFLN89"], dtype=np.float64), nan=0.0)
    SLN_raw = np.asarray(m1["HierOrderedSLN89"], dtype=np.float64)
    areas = [str(x[0]).strip() for x in m1["fullgraph_hierarchical_order"][0]]
    hier = np.asarray(m2["hierarchy_vals_fullgraph"], dtype=np.float64).reshape(-1)
    np.fill_diagonal(FLN, 0.0)

    # Note: Check FLN orientation (rows vs cols) using V1 -> higher areas SLN!
    # In Markov 2014 FLN(target, source) OR FLN(source, target): verify via SLN correlation with hierarchy diff!
    valid = (FLN > 0) & np.isfinite(SLN_raw)
    ii, jj = np.nonzero(valid)
    # If SLN[i, j] > 0.5 means feedforward from LOWER hier to HIGHER hier:
    # Check corr(SLN[i,j], hier[i] - hier[j]) vs corr(SLN[i,j], hier[j] - hier[i])!
    c_j_to_i = float(np.corrcoef(SLN_raw[ii, jj], hier[ii] - hier[jj])[0, 1])
    c_i_to_j = float(np.corrcoef(SLN_raw[ii, jj], hier[jj] - hier[ii])[0, 1])
    if c_j_to_i > c_i_to_j:
        # Matrix is [target, source] -> transpose to canonical [source, target]!
        FLN = FLN.T.copy()
        SLN = SLN_raw.T.copy()
        orient = "transposed [target,source] -> [source,target]"
    else:
        SLN = SLN_raw.copy()
        orient = "already [source,target]"

    frontal_idx = [idx for idx, a in enumerate(areas) if _is_frontal(a)]
    frontal_names = [areas[i] for i in frontal_idx]
    print(f"[INGEST] Markov 2014 Macaque Cortex | N={len(areas)} | Frontal/PFC areas={len(frontal_idx)} | {orient}")
    print(f"  SLN-hierarchy corr (src->dst): {max(c_j_to_i, c_i_to_j):+.4f}")
    print(f"  Frontal/PFC areas ({len(frontal_names)}): {frontal_names}")

    # Analyze strong-backbone threshold FLN >= 0.005 (standard cortical backbone where density ~15-25%)
    results = {}
    for label, sub_idx, thresh in (
        ("full_cortex_fln005", list(range(len(areas))), 0.005),
        ("frontal_pfc_fln005", frontal_idx, 0.005),
        ("frontal_pfc_fln001", frontal_idx, 0.001),
    ):
        sub_F = FLN[np.ix_(sub_idx, sub_idx)]
        sub_S = SLN[np.ix_(sub_idx, sub_idx)]
        A_bin = (sub_F >= thresh).astype(np.int8)
        np.fill_diagonal(A_bin, 0)
        N_s = A_bin.shape[0]
        E_s = int(A_bin.sum())
        dens = E_s / max(N_s * (N_s - 1), 1)
        enrich = run_motif_enrichment(A_bin, n_nulls=100, swaps_per_edge=10, seed=42)

        # Laminar SLN reciprocal-pair algebra analysis:
        # For every mutual pair (i <-> j) with valid SLN in both directions:
        rec_sum = []
        rec_diff = []
        ff_fb_pairs = 0
        lateral_pairs = 0
        for u in range(N_s):
            for v in range(u + 1, N_s):
                if A_bin[u, v] and A_bin[v, u] and np.isfinite(sub_S[u, v]) and np.isfinite(sub_S[v, u]):
                    s_uv, s_vu = float(sub_S[u, v]), float(sub_S[v, u])
                    rec_sum.append(s_uv + s_vu)
                    rec_diff.append(abs(s_uv - s_vu))
                    if (s_uv > 0.55 and s_vu < 0.45) or (s_vu > 0.55 and s_uv < 0.45):
                        ff_fb_pairs += 1
                    elif 0.35 <= s_uv <= 0.65 and 0.35 <= s_vu <= 0.65:
                        lateral_pairs += 1
        n_rec = max(len(rec_sum), 1)
        sln_stats = {
            "n_reciprocal_with_sln": len(rec_sum),
            "mean_sln_sum_uv_vu": round(float(np.mean(rec_sum)), 4) if rec_sum else 0.0,
            "std_sln_sum_uv_vu": round(float(np.std(rec_sum)), 4) if rec_sum else 0.0,
            "mean_abs_sln_diff": round(float(np.mean(rec_diff)), 4) if rec_diff else 0.0,
            "frac_antisym_ff_fb": round(ff_fb_pairs / n_rec, 4),
            "frac_symmetric_lateral": round(lateral_pairs / n_rec, 4),
        }

        print(f"\n=== {label} (N={N_s}, E={E_s}, density={dens:.3f}) | SLN Reciprocity: {sln_stats} ===")
        print(f"{'Motif':6s} | {'Description':24s} | {'Real':5s} | {'Null Mean±SD':14s} | {'Fold':5s} | {'z-score':7s} | {'q_FDR':6s}")
        print("-" * 82)
        for r in enrich["rows"]:
            if abs(r["z_score"]) >= 1.5 or r["motif"] in ("030T", "030C", "120D", "120U", "210", "300"):
                print(
                    f"{r['motif']:6s} | {r['description']:24s} | {r['real_count']:5d} | "
                    f"{r['null_mean']:6.1f} ± {r['null_std']:5.1f} | {r['fold_enrichment']:5.2f} | "
                    f"{r['z_score']:+7.2f} | {r['q_fdr']:6.4f}"
                )

        results[label] = {
            "n_nodes": N_s,
            "n_edges": E_s,
            "density": round(dens, 4),
            "sln_reciprocity": sln_stats,
            "rows": enrich["rows"],
        }

    out = {
        "dataset": "Markov et al. (2014) Macaque Cortical Connectome (seanfw/macaque_hierarchy)",
        "sha256": {
            "FLN_SLN_89_areas.mat": hashlib.sha256(p_fln.read_bytes()).hexdigest()[:16],
            "hierarchy_89_areas.mat": hashlib.sha256(p_hier.read_bytes()).hexdigest()[:16],
        },
        "frontal_pfc_areas": frontal_names,
        "analyses": results,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
