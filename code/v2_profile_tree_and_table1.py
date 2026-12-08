#!/usr/bin/env python3
"""
Compute clinical Table 1 (LIDC-IDRI Train/Cal/Test/Overall baseline characteristics +
pathology & external cohorts) and fit a zero-leakage MED3pa-inspired Profile-Level
Interpretable Decision Tree on Track 2 single-reader episodes.

Zero-leakage guarantee:
- Uses ONLY single initial reader r1's own semantic/malignancy ratings (never multi-reader
  averages such as mean_diameter or mean_volume).
- Targets are computed strictly from the UNSEEN other radiologists {r' != r1}.
- Tree splits are learned strictly on Train+Cal (694 patients / 1,506 R>=2 nodules /
  4,875 reading episodes) and audited on the patient-disjoint Test set (159 patients /
  374 R>=2 nodules / 1,213 reading episodes).
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import roc_auc_score

ROOT = Path("/root/autodl-tmp/codex-migration/root/code/rh-workspace/me/lidc-reader-disagreement")
DATA_DIR = ROOT / "07-engineering/data"
RES_DIR = ROOT / "07-engineering/results"

MORPH_8 = [
    "subtlety", "internalStructure", "calcification", "sphericity",
    "margin", "lobulation", "spiculation", "texture"
]


def expand_single_reader_episodes(df_r2: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in df_r2.iterrows():
        nr = int(row["num_readers"])
        mal = [int(x) for x in str(row["malignancy_ratings"]).split(",")]
        feats = {c: [int(x) for x in str(row[f"{c}_ratings"]).split(",")] for c in MORPH_8}
        for r1 in range(nr):
            others = [mal[j] for j in range(nr) if j != r1]
            y_r1 = mal[r1]
            other_mean = float(np.mean(others))
            other_var = float(np.var(others, ddof=0))
            gap2_any = int(any(abs(y_o - y_r1) >= 2 for y_o in others))
            # Direct cross-camp conflict between r1 and any unseen reader
            conflict_any = int(any((y_r1 <= 2 and y_o >= 4) or (y_r1 >= 4 and y_o <= 2) for y_o in others))
            # Expected squared error of single reader against unseen other readers
            expected_se = float(np.mean([(y_r1 - y_o) ** 2 for y_o in others]))
            ep = {
                "nodule_id": row["nodule_id"],
                "patient_id": row["patient_id"],
                "split": row["split"],
                "num_readers": nr,
                "malignancy_r1": y_r1,
                "gap2_unseen": gap2_any,
                "conflict_unseen": conflict_any,
                "expected_se_unseen": expected_se,
                "other_mean": other_mean,
            }
            for c in MORPH_8:
                ep[c] = feats[c][r1]
            rows.append(ep)
    return pd.DataFrame(rows)


def describe_split(df_all: pd.DataFrame, split_name: str):
    sub = df_all if split_name == "overall" else df_all[df_all["split"] == split_name]
    r2 = sub[sub["num_readers"] >= 2]
    # Unbiased pairwise major disagreement rate across R>=2 nodules
    pw_gap2 = []
    pw_conf = []
    for _, row in r2.iterrows():
        mal = [int(x) for x in str(row["malignancy_ratings"]).split(",")]
        nr = len(mal)
        diffs = [abs(mal[a] - mal[b]) >= 2 for a in range(nr) for b in range(a + 1, nr)]
        confs = [
            (mal[a] <= 2 and mal[b] >= 4) or (mal[a] >= 4 and mal[b] <= 2)
            for a in range(nr) for b in range(a + 1, nr)
        ]
        pw_gap2.append(float(np.mean(diffs)))
        pw_conf.append(float(np.mean(confs)))

    return {
        "patients_annotated": int(sub["patient_id"].nunique()),
        "patients_r2plus": int(r2["patient_id"].nunique()),
        "series_annotated": int(sub["series_instance_uid"].nunique()),
        "series_r2plus": int(r2["series_instance_uid"].nunique()),
        "nodules_total": int(len(sub)),
        "nodules_r1": int((sub["num_readers"] == 1).sum()),
        "nodules_r1_pct": round(float((sub["num_readers"] == 1).mean() * 100), 1),
        "nodules_r2plus": int(len(r2)),
        "nodules_r2": int((r2["num_readers"] == 2).sum()),
        "nodules_r3": int((r2["num_readers"] == 3).sum()),
        "nodules_r4plus": int((r2["num_readers"] >= 4).sum()),
        "single_reader_episodes": int(r2["num_readers"].sum()),
        "diameter_median_mm": round(float(r2["mean_diameter"].median()), 1),
        "diameter_q1_mm": round(float(r2["mean_diameter"].quantile(0.25)), 1),
        "diameter_q3_mm": round(float(r2["mean_diameter"].quantile(0.75)), 1),
        "volume_median_mm3": round(float(r2["mean_volume"].median()), 1),
        "volume_q1_mm3": round(float(r2["mean_volume"].quantile(0.25)), 1),
        "volume_q3_mm3": round(float(r2["mean_volume"].quantile(0.75)), 1),
        "malignancy_mean_sd": [round(float(r2["malignancy_mean"].mean()), 2), round(float(r2["malignancy_mean"].std()), 2)],
        "gap2_nodule_n": int((r2["malignancy_range"] >= 2).sum()),
        "gap2_nodule_pct": round(float((r2["malignancy_range"] >= 2).mean() * 100), 1),
        "conflict_nodule_n": int(r2["malignancy_direct_conflict"].sum()),
        "conflict_nodule_pct": round(float(r2["malignancy_direct_conflict"].mean() * 100), 1),
        "pairwise_gap2_pct": round(float(np.mean(pw_gap2) * 100), 1),
        "pairwise_conflict_pct": round(float(np.mean(pw_conf) * 100), 1),
    }


def extract_tree_rules(clf: DecisionTreeClassifier, feature_names):
    tree = clf.tree_
    rules = {}

    def recurse(node_id, path):
        if tree.feature[node_id] == -2:
            rules[int(node_id)] = " AND ".join(path) if path else "ALL"
            return
        fname = feature_names[tree.feature[node_id]]
        thr = tree.threshold[node_id]
        # Features are integer ordinal scores 1..5 (or 1..6 for calcification)
        thr_int = int(np.floor(thr))
        recurse(tree.children_left[node_id], path + [f"{fname} <= {thr_int}"])
        recurse(tree.children_right[node_id], path + [f"{fname} >= {thr_int + 1}"])

    recurse(0, [])
    return rules


def fit_and_audit_profile_tree(ep_df: pd.DataFrame, feature_cols, setting_name: str, max_depth=3, min_samples_leaf=120):
    tr = ep_df[ep_df["split"].isin(["train", "cal"])].copy()
    te = ep_df[ep_df["split"] == "test"].copy()

    clf = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=42,
    )
    clf.fit(tr[feature_cols].values, tr["gap2_unseen"].values)

    tr_prob = clf.predict_proba(tr[feature_cols].values)[:, 1]
    te_prob = clf.predict_proba(te[feature_cols].values)[:, 1]
    tr_auc = float(roc_auc_score(tr["gap2_unseen"].values, tr_prob))
    te_auc = float(roc_auc_score(te["gap2_unseen"].values, te_prob))

    rules = extract_tree_rules(clf, feature_cols)
    tr_leaves = clf.apply(tr[feature_cols].values)
    te_leaves = clf.apply(te[feature_cols].values)

    tr["leaf"] = tr_leaves
    te["leaf"] = te_leaves

    profiles = []
    for leaf_id in sorted(rules.keys()):
        tr_sub = tr[tr["leaf"] == leaf_id]
        te_sub = te[te["leaf"] == leaf_id]
        profiles.append({
            "leaf_id": int(leaf_id),
            "rule": rules[leaf_id],
            "traincal_n": int(len(tr_sub)),
            "traincal_gap2_pct": round(float(tr_sub["gap2_unseen"].mean() * 100), 1),
            "test_n": int(len(te_sub)),
            "test_share_pct": round(float(len(te_sub) / len(te) * 100), 1),
            "test_gap2_n": int(te_sub["gap2_unseen"].sum()),
            "test_gap2_pct": round(float(te_sub["gap2_unseen"].mean() * 100), 1) if len(te_sub) else 0.0,
            "test_conflict_pct": round(float(te_sub["conflict_unseen"].mean() * 100), 1) if len(te_sub) else 0.0,
            "test_expected_mse": round(float(te_sub["expected_se_unseen"].mean()), 3) if len(te_sub) else 0.0,
        })

    profiles.sort(key=lambda x: x["traincal_gap2_pct"], reverse=True)

    # Vectorized patient-clustered bootstrap (1,000 draws) between highest-risk and lowest-risk profile on Test
    hi_leaf = profiles[0]["leaf_id"]
    lo_leaf = profiles[-1]["leaf_id"]
    rng = np.random.RandomState(42)
    pids = te["patient_id"].unique()
    n_p = len(pids)
    hi_n = np.zeros(n_p)
    hi_y = np.zeros(n_p)
    lo_n = np.zeros(n_p)
    lo_y = np.zeros(n_p)
    for idx, pid in enumerate(pids):
        g = te[te["patient_id"] == pid]
        gh = g[g["leaf"] == hi_leaf]["gap2_unseen"]
        gl = g[g["leaf"] == lo_leaf]["gap2_unseen"]
        hi_n[idx], hi_y[idx] = len(gh), gh.sum()
        lo_n[idx], lo_y[idx] = len(gl), gl.sum()
    samp_idx = rng.randint(0, n_p, size=(1000, n_p))
    bh_n = hi_n[samp_idx].sum(axis=1)
    bh_y = hi_y[samp_idx].sum(axis=1)
    bl_n = lo_n[samp_idx].sum(axis=1)
    bl_y = lo_y[samp_idx].sum(axis=1)
    valid = (bh_n > 0) & (bl_n > 0)
    diffs = ((bh_y[valid] / bh_n[valid]) - (bl_y[valid] / bl_n[valid])) * 100.0
    p_val = float(2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))

    # Top-2 highest-risk profiles cumulative capture on Test
    top2_leaves = {profiles[0]["leaf_id"], profiles[1]["leaf_id"]}
    top2_te = te[te["leaf"].isin(top2_leaves)]
    top2_share = round(float(len(top2_te) / len(te) * 100), 1)
    top2_capture = round(float(top2_te["gap2_unseen"].sum() / te["gap2_unseen"].sum() * 100), 1)
    top2_rate = round(float(top2_te["gap2_unseen"].mean() * 100), 1)

    return {
        "setting": setting_name,
        "features": feature_cols,
        "max_depth": max_depth,
        "min_samples_leaf": min_samples_leaf,
        "traincal_auc": round(tr_auc, 4),
        "test_auc": round(te_auc, 4),
        "test_overall_gap2_pct": round(float(te["gap2_unseen"].mean() * 100), 1),
        "test_overall_conflict_pct": round(float(te["conflict_unseen"].mean() * 100), 1),
        "n_profiles": len(profiles),
        "profiles": profiles,
        "highest_vs_lowest_test_diff_pp": round(profiles[0]["test_gap2_pct"] - profiles[-1]["test_gap2_pct"], 1),
        "highest_vs_lowest_ci95_pp": [round(float(np.percentile(diffs, 2.5)), 1), round(float(np.percentile(diffs, 97.5)), 1)],
        "highest_vs_lowest_p": p_val,
        "top2_test_share_pct": top2_share,
        "top2_test_gap2_rate_pct": top2_rate,
        "top2_test_capture_pct": top2_capture,
        "tree_text": export_text(clf, feature_names=feature_cols),
    }


def main():
    df = pd.read_csv(DATA_DIR / "nodules_metadata.csv")
    splits_json = json.loads((DATA_DIR / "patient_splits.json").read_text())
    rm = json.loads((RES_DIR / "results_master.json").read_text())

    table1 = {
        "total_lidc_patients_all": len(splits_json["patients"]),
        "train": describe_split(df, "train"),
        "cal": describe_split(df, "cal"),
        "test": describe_split(df, "test"),
        "overall": describe_split(df, "overall"),
        "manufacturers_r2": rm["phase2b"]["manufacturers"],
    }

    r2 = df[df["num_readers"] >= 2].copy()
    ep_df = expand_single_reader_episodes(r2)

    tree_b1 = fit_and_audit_profile_tree(ep_df, MORPH_8, "B1_R1_MorphOnly", max_depth=3, min_samples_leaf=150)
    tree_b2 = fit_and_audit_profile_tree(ep_df, MORPH_8 + ["malignancy_r1"], "B2_R1_FullReport", max_depth=3, min_samples_leaf=150)

    out = {
        "table1": table1,
        "profile_tree_b1": tree_b1,
        "profile_tree_b2": tree_b2,
    }
    out_path = RES_DIR / "TABLE1_AND_PROFILE_TREE.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_path}")

    print("\n=== TABLE 1 SUMMARY ===")
    for k in ["train", "cal", "test", "overall"]:
        s = table1[k]
        print(f"  {k:7s}: pts_ann={s['patients_annotated']} (R>=2:{s['patients_r2plus']}), "
              f"nod={s['nodules_total']} (R=1:{s['nodules_r1']} [{s['nodules_r1_pct']}%], R>=2:{s['nodules_r2plus']}), "
              f"ep={s['single_reader_episodes']}, diam={s['diameter_median_mm']} [{s['diameter_q1_mm']}-{s['diameter_q3_mm']}], "
              f"gap2={s['gap2_nodule_pct']}%, conf={s['conflict_nodule_pct']}%, pw_gap2={s['pairwise_gap2_pct']}%")

    for name, res in [("B1 (Morph Only)", tree_b1), ("B2 (Full Report)", tree_b2)]:
        print(f"\n=== PROFILE TREE: {name} ===")
        print(f"  Train+Cal AUROC={res['traincal_auc']} | Test AUROC={res['test_auc']} | "
              f"Hi-Lo diff={res['highest_vs_lowest_test_diff_pp']} pp (95% CI {res['highest_vs_lowest_ci95_pp']}, P={res['highest_vs_lowest_p']:.4f})")
        print(f"  Top-2 profiles: share={res['top2_test_share_pct']}%, rate={res['top2_test_gap2_rate_pct']}%, capture={res['top2_test_capture_pct']}%")
        for p in res["profiles"]:
            print(f"    Leaf {p['leaf_id']:2d}: TrCal={p['traincal_gap2_pct']:4.1f}% (n={p['traincal_n']:4d}) | "
                  f"Test={p['test_gap2_pct']:4.1f}% (n={p['test_n']:3d}, {p['test_share_pct']:4.1f}%, conf={p['test_conflict_pct']:4.1f}%, MSE={p['test_expected_mse']:.2f}) | {p['rule']}")


if __name__ == "__main__":
    main()
