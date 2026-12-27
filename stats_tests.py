"""Statistical tests: are the differences in average score between groups real, or could they be chance?

Run: python stats_tests.py

For each background factor this runs a one-way ANOVA across all its groups. For factors with
exactly two groups it also runs a Welch t-test. Because five factors are tested, the
significance threshold is divided by 5 (Bonferroni correction).
"""

import numpy as np
import pandas as pd
from scipy import stats

from data import CATEGORICAL, DATA_PATH, RESULTS, TARGET, load_data

ALPHA = 0.05


def analyse_factor(df, factor):
    groups = [part[TARGET].to_numpy() for _, part in df.groupby(factor)]
    f_stat, p_value = stats.f_oneway(*groups)

    # Eta squared: share of the total variation in scores explained by this factor
    grand_mean = df[TARGET].mean()
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    ss_total = ((df[TARGET] - grand_mean) ** 2).sum()

    row = {
        "factor": factor,
        "groups": len(groups),
        "F": f_stat,
        "p_value": p_value,
        "eta_squared": ss_between / ss_total if ss_total > 0 else 0.0,
        "welch_t_p_value": np.nan,
    }
    if len(groups) == 2:
        row["welch_t_p_value"] = stats.ttest_ind(groups[0], groups[1], equal_var=False).pvalue
    return row


def run(data_path=DATA_PATH, results_dir=RESULTS):
    df = load_data(data_path)
    table = pd.DataFrame([analyse_factor(df, factor) for factor in CATEGORICAL])
    threshold = ALPHA / len(CATEGORICAL)
    table["significant_after_correction"] = table["p_value"] < threshold

    results_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(results_dir / "group_tests.csv", index=False)

    print(f"Significance threshold after Bonferroni correction: {threshold:.3f}\n")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    return table


if __name__ == "__main__":
    run()
