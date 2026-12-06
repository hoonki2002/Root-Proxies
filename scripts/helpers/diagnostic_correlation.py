"""Correlate the count bias of probes on diagnostic proxies with their count bias on real shifted leaves
(tab:diag, tab:diag23, tab:diagwithin).

Inputs
  --diag-json   output of analysis/diagnostic_bias.py for one axis (own-mean or reference calibration, CALREF)
  --real-log    RESULT lines of rootproxies.probe on the shifted k=50 leaves of that axis (frac 2%: evfrA; imbalance R=100: evimbB),
                one line per probe, as printed by `PROBE_MODE=eval python -m rootproxies.probe ...` (prefix text before RESULT is ignored)
  --axis        frac | imbalance   (selects the most extreme diagnostic third: lowest fraction / highest imbalance ratio)

Output: Spearman / Pearson over all probes and without the k=20-only probe, the linear map shifted ~ slope * diag + intercept
(fitted without the k=20 outlier) with its leave-one-out error, and within-group statistics.

Verified against the paper's numbers: with the reference-calibrated diagnostic (CALREF) this reproduces tab:diag23 (slope 1.09 /
intercept -5.8, LOO 4.0, raw 7.8, spread 19.3 for the data fraction) and tab:diagwithin (group correlations, pooled 0.83 / 0.82,
leave-one-group-out 8.1 / 4.0 with spread 19.7 / 6.6).
Note: the original within-group analysis was an interactive computation; this script and its group assignment (groups of
6 / 8 / 6 / 3 probes) are a reconstruction that reproduces the stored numbers (results file within_cluster_stats.json).
"""
import argparse
import json
import re

import numpy as np
from scipy.stats import pearsonr, spearmanr

GROUPS = {  # axes covered by each probe's training pool
    "no k variation": ["real", "realall+proxy1600_SupViT_qA1600", "realall+proxy400_SupViT_lpft15new", "realall+proxy800_SupViT_plain50_s200",
                       "realall+proxy1600_SupViT_augnoise_calnone", "realall+proxy400_SupViT_lpft15k20"],
    "k only": ["realall+proxy400_SupViT_plainkmixL_s400", "realall+proxy50_SupViT_lpft15kmix", "realall+proxy100_SupViT_lpft15kmix",
               "realall+proxy400_SupViT_lpft15kmix", "realall+proxy800_SupViT_lpft15kmix", "realall+proxy1600_SupViT_augunion_calnone",
               "realall+proxy400_SupViT_fullkmix", "realall+proxy400_SupViT_lpft15kmix_shuf"],
    "k + matched": ["realall+proxy2000_SupViT_qB2000", "realall+proxy2400_SupViT_qD2400", "realall+proxy840_SupViT_eqc",
                    "realall+proxy800_SupViT_lfcombo", "realall+proxy800_SupViT_k50kmix", "realall+proxy800_SupViT_mj50mjkmix"],
    "k + data fraction": ["realall+proxy400_SupViT_pfrmix", "realall+proxy2400_SupViT_qC2400", "realall+proxy2800_SupViT_qE2800"],
}
K20 = "realall+proxy400_SupViT_lpft15k20"


def real_bias(path):
    out = {}
    for line in open(path):
        m = re.search(r"RESULT (\S+) (\{.*\})", line)
        if m:
            row = json.loads(m.group(2)); out[re.sub(r"_seed\d+$", "", m.group(1))] = row["k50"]["pred_pos"] - 50.0
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diag-json", required=True); ap.add_argument("--real-log", required=True)
    ap.add_argument("--axis", required=True, choices=["frac", "imbalance"]); ap.add_argument("--out", default="")
    a = ap.parse_args()
    d = json.load(open(a.diag_json)); rb = real_bias(a.real_log)
    ext = 0 if a.axis == "frac" else 2
    probes = [p for p in d["probes"] if p in rb]
    x = np.array([d["probes"][p]["bins"][ext]["pp_err"] for p in probes]); y = np.array([rb[p] for p in probes])
    res = {"n": len(probes), "spearman": spearmanr(x, y)[0], "pearson": pearsonr(x, y)[0]}
    keep = np.array([p != K20 for p in probes])
    res["spearman_wo_k20"] = spearmanr(x[keep], y[keep])[0]
    xs, ys = x[keep], y[keep]; slope, icpt = np.polyfit(xs, ys, 1)
    loo = [abs(np.polyval(np.polyfit(np.delete(xs, i), np.delete(ys, i), 1), xs[i]) - ys[i]) for i in range(len(xs))]
    res.update(slope=slope, intercept=icpt, loo_err=float(np.mean(loo)), raw_err=float(np.mean(np.abs(xs - ys))), spread=float(np.std(ys)))
    grp = {p: g for g, ps in GROUPS.items() for p in ps}
    res["groups"] = {}
    xc, yc = [], []
    for g in GROUPS:
        idx = [i for i, p in enumerate(probes) if grp.get(p) == g]
        if len(idx) >= 3:
            res["groups"][g] = {"n": len(idx), "spearman": spearmanr(x[idx], y[idx])[0], "pearson": pearsonr(x[idx], y[idx])[0]}
        xc += list(x[idx] - x[idx].mean()); yc += list(y[idx] - y[idx].mean())
    res["pooled_within"] = {"spearman": spearmanr(xc, yc)[0], "pearson": pearsonr(xc, yc)[0]}
    errs = []  # leave-one-group-out: fit the linear map on the other groups (all probes), predict every probe of the held-out group
    for g in GROUPS:
        tr = [i for i, p in enumerate(probes) if grp.get(p) != g]
        te = [i for i, p in enumerate(probes) if grp.get(p) == g]
        if te:
            c = np.polyfit(x[tr], y[tr], 1); errs += list(np.abs(np.polyval(c, x[te]) - y[te]))
    res["leave_one_group_out_err"] = float(np.mean(errs)); res["spread_all"] = float(np.std(y))
    res = json.loads(json.dumps(res, default=float))
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
