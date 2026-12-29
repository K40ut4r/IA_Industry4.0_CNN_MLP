"""E7: explaining the E1 Random Forest (force, and force + controller) under both protocols.

Usage: python -m machinaiq.pipelines.e7_explain

The E1 models were not saved, so each fold's model is refitted in memory with the E1 settings and
seed. The refit must reproduce the saved E1 test predictions (max abs difference <= ``e7.repro_tol``)
or the run stops: E7 explains the exact models that were scored, and writes nothing into E1.

Per protocol x fold x input set:
- exact TreeSHAP on the held-out runs (additivity checked row by row);
- grouped permutation importance on the held-out runs (increase in layer MAE), per feature and per
  feature family;
- leave-one-machine-out only: TreeSHAP on the training runs too, for the matched-wear decomposition
  of each held-out machine's bias.

Outputs (reports/e7/)
- reproduction.csv: refit vs saved E1 predictions, and permutation baseline vs E1 layer MAE
- importance.csv, family_importance.csv: SHAP share and permutation increase per fold
- stability.csv: pairwise agreement of rankings between folds
- consistency.csv: LOTO vs LOMO, force vs force + controller, SHAP vs permutation
- machine_bias.csv, machine_bias_by_bin.csv: matched-wear decomposition per held-out machine
- feature_shift.csv: standardised feature shift of each held-out machine at matched wear
- data/processed/e7_shap.parquet: every attribution
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr

from machinaiq.analysis.explain import (
    family_map,
    family_phi,
    feature_shift,
    importance_share,
    layer_means,
    matched_wear_decomposition,
    pairwise_stability,
    permutation_importance,
    tree_shap,
)
from machinaiq.config import PROJECT_ROOT, params
from machinaiq.evaluation.splits import grouped_folds
from machinaiq.features.signal import feature_groups
from machinaiq.models.classical import make_model

META = ["filename", "machine", "tool", "layer", "wear"]
MODEL = "random_forest"


def _job(feats, protocol, fold, input_set, cols, e1, cfg, saved):
    fmap = family_map(cols, cfg["families"])
    est = make_model(MODEL, e1["models"][MODEL], e1["seed"]).set_params(n_jobs=1)
    y = feats["wear"].to_numpy(float)
    X = feats[cols].to_numpy(float)
    est.fit(X[fold.train], y[fold.train])
    test_meta = feats[META].iloc[fold.test].reset_index(drop=True)
    pred = est.predict(X[fold.test])
    ref = saved.loc[test_meta.filename].to_numpy()
    diff = float(np.abs(pred - ref).max())
    if diff > cfg["repro_tol"]:
        raise AssertionError(f"{protocol} {fold.name} {input_set}: refit differs from E1 by {diff:.2e}")
    key = {"protocol": protocol, "fold": fold.name, "input_set": input_set}

    base, phi = tree_shap(est, X[fold.test], pred, cfg["additivity_tol"])
    fam = family_phi(phi, cols, fmap)
    shap_rows = [test_meta.assign(split="test", base=base, pred=pred).join(pd.DataFrame(phi, columns=cols))]

    groups = {c: [i] for i, c in enumerate(cols)}
    fam_groups = {f: [cols.index(c) for c in cols if fmap[c] == f] for f in fam.columns}
    perm = permutation_importance(est.predict, X[fold.test], test_meta, groups, cfg["n_repeats"], cfg["seed"])
    fperm = permutation_importance(
        est.predict, X[fold.test], test_meta, fam_groups, cfg["n_repeats"], cfg["seed"]
    )
    imp = pd.DataFrame({"feature": cols, "family": [fmap[c] for c in cols]})
    imp["shap_share"] = importance_share(pd.DataFrame(phi, columns=cols)).to_numpy()
    imp["shap_mean_signed"] = phi.mean(axis=0)
    imp = imp.merge(perm.rename(columns={"name": "feature"}), on="feature")
    fimp = pd.DataFrame({"family": fam.columns, "shap_share": importance_share(fam).to_numpy()})
    fimp["n_features"] = [len(fam_groups[f]) for f in fam.columns]
    fimp = fimp.merge(fperm.rename(columns={"name": "family"}), on="family")

    out = {
        "repro": {**key, "n_test": len(fold.test), "max_abs_diff": diff, "base_value": base},
        "importance": imp.assign(**key),
        "family_importance": fimp.assign(**key),
    }
    if protocol == "leave_one_machine_out":
        tr_meta = feats[META].iloc[fold.train].reset_index(drop=True)
        tr_pred = est.predict(X[fold.train])
        tr_base, tr_phi = tree_shap(est, X[fold.train], tr_pred, cfg["additivity_tol"])
        assert abs(tr_base - base) < 1e-9
        shap_rows.append(
            tr_meta.assign(split="train", base=tr_base, pred=tr_pred).join(pd.DataFrame(tr_phi, columns=cols))
        )
        tr_fam = family_phi(tr_phi, cols, fmap)
        lt = layer_means(test_meta.assign(pred=pred), fam)
        lr = layer_means(tr_meta.assign(pred=tr_pred), tr_fam)
        by_bin, total = matched_wear_decomposition(lt, lr, list(fam.columns), cfg["wear_bin_edges"])
        out["bias_by_bin"] = by_bin.assign(**key)
        out["bias"] = {**key, **total}
        ft = layer_means(test_meta, feats[cols].iloc[fold.test].reset_index(drop=True))
        fr = layer_means(tr_meta, feats[cols].iloc[fold.train].reset_index(drop=True))
        shift = feature_shift(ft, fr, cols, cfg["wear_bin_edges"])
        out["shift"] = pd.DataFrame(
            {"feature": cols, "family": [fmap[c] for c in cols], "std_shift": shift.to_numpy()}
        ).assign(**key)
    out["shap"] = pd.concat(shap_rows, ignore_index=True).assign(**key)
    return out


def stability(imp: pd.DataFrame, fimp: pd.DataFrame, top_k: int) -> pd.DataFrame:
    rows = []
    for level, df, item in [("feature", imp, "feature"), ("family", fimp, "family")]:
        for (protocol, input_set), g in df.groupby(["protocol", "input_set"]):
            for metric in ("shap_share", "perm_increase"):
                k = top_k if level == "feature" else 2
                rows.append(
                    {
                        "level": level,
                        "protocol": protocol,
                        "input_set": input_set,
                        "metric": metric,
                        "top_k": k,
                        **{
                            kk.replace(f"top{k}_", "topk_"): v
                            for kk, v in pairwise_stability(g, "fold", item, metric, k).items()
                        },
                    }
                )
    return pd.DataFrame(rows)


def consistency(imp: pd.DataFrame, fimp: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlations between fold-mean importance vectors, and SHAP vs permutation per fold."""
    rows = []

    def rho(a, b):
        a, b = a.align(b, join="inner")
        return float(spearmanr(a, b).statistic), len(a)

    for level, df, item in [("feature", imp, "feature"), ("family", fimp, "family")]:
        mean = df.groupby(["protocol", "input_set", item])[["shap_share", "perm_increase"]].mean()
        for input_set in df.input_set.unique():
            for metric in ("shap_share", "perm_increase"):
                r, n = rho(
                    mean.loc[("leave_one_tool_out", input_set)][metric],
                    mean.loc[("leave_one_machine_out", input_set)][metric],
                )
                rows.append(
                    {
                        "level": level,
                        "comparison": "LOTO vs LOMO",
                        "input_set": input_set,
                        "protocol": "",
                        "fold": "mean",
                        "metric": metric,
                        "spearman": r,
                        "n_items": n,
                    }
                )
        for protocol in df.protocol.unique():
            for metric in ("shap_share", "perm_increase"):
                r, n = rho(mean.loc[(protocol, "force")][metric], mean.loc[(protocol, "both")][metric])
                rows.append(
                    {
                        "level": level,
                        "comparison": "force vs both (shared items)",
                        "input_set": "",
                        "protocol": protocol,
                        "fold": "mean",
                        "metric": metric,
                        "spearman": r,
                        "n_items": n,
                    }
                )
        for (protocol, input_set, fold), g in df.groupby(["protocol", "input_set", "fold"]):
            r, n = rho(g.set_index(item).shap_share, g.set_index(item).perm_increase)
            rows.append(
                {
                    "level": level,
                    "comparison": "SHAP vs permutation",
                    "input_set": input_set,
                    "protocol": protocol,
                    "fold": fold,
                    "metric": "",
                    "spearman": r,
                    "n_items": n,
                }
            )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=PROJECT_ROOT)
    args = ap.parse_args(argv)
    allp = params()
    cfg, e1 = allp["e7"], allp["e1"]
    feats = pd.read_parquet(args.root / "data" / "processed" / "features.parquet")
    groups = feature_groups(list(feats.columns))
    e1p = pd.read_parquet(args.root / "data" / "processed" / "e1_predictions.parquet")
    e1p = e1p[e1p.model == MODEL]
    e1m = pd.read_csv(args.root / "reports" / "e1" / "fold_metrics.csv")

    tasks = []
    for protocol in cfg["protocols"]:
        for fold in grouped_folds(feats, protocol):
            for input_set in cfg["input_sets"]:
                s = e1p[(e1p.protocol == protocol) & (e1p.fold == fold.name) & (e1p.input_set == input_set)]
                if len(s) != len(fold.test):
                    raise AssertionError(f"E1 predictions missing for {protocol} {fold.name} {input_set}")
                tasks.append((protocol, fold, input_set, s.set_index("filename").pred))
    res = Parallel(n_jobs=cfg["n_jobs"], verbose=5)(
        delayed(_job)(feats, p, f, i, groups[i], e1, cfg, s) for p, f, i, s in tasks
    )

    def cat(k):
        return pd.concat(
            [r[k] if isinstance(r[k], pd.DataFrame) else pd.DataFrame([r[k]]) for r in res if k in r],
            ignore_index=True,
        )

    repro = cat("repro")
    imp, fimp = cat("importance"), cat("family_importance")
    base = imp.groupby(["protocol", "fold", "input_set"]).base_layer_mae.first().reset_index()
    repro = repro.merge(base, on=["protocol", "fold", "input_set"]).merge(
        e1m[e1m.model == MODEL][["protocol", "fold", "input_set", "layer_mae"]].rename(
            columns={"layer_mae": "e1_layer_mae"}
        ),
        on=["protocol", "fold", "input_set"],
    )
    gap = (repro.base_layer_mae - repro.e1_layer_mae).abs().max()
    if gap > 6e-4:  # fold_metrics.csv is rounded to 3 decimals
        raise AssertionError(f"permutation baseline differs from E1 layer MAE by {gap:.2e}")
    print(f"{len(repro)} refits reproduce E1 (max abs prediction difference {repro.max_abs_diff.max():.1e})")

    out = args.root / "reports" / "e7"
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "reproduction": repro,
        "importance": imp,
        "family_importance": fimp,
        "stability": stability(imp, fimp, cfg["top_k"]),
        "consistency": consistency(imp, fimp),
        "machine_bias": cat("bias"),
        "machine_bias_by_bin": cat("bias_by_bin"),
        "feature_shift": cat("shift"),
    }
    for name, t in tables.items():
        t.round(6).to_csv(out / f"{name}.csv", index=False, lineterminator="\n")
    cat("shap").to_parquet(args.root / "data" / "processed" / "e7_shap.parquet", index=False)
    print(tables["stability"].to_string(index=False))


if __name__ == "__main__":
    main()
