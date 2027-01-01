from preprocessing import X_train, y_train, X_test

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt


import shap

seeds = [42, 99, 123, 777, 2025]

rankings = {}

for seed in seeds:
    print(f"\n{'=' * 50}")
    print(f"Seed: {seed}")
    print(f"{'=' * 50}")

    # xgb_model = XGBClassifier(
    #     n_estimators=300,
    #     learning_rate=0.05,
    #     max_depth=6,
    #     subsample=0.8,
    #     colsample_bytree=0.8,
    #     objective='binary:logistic',
    #     eval_metric='logloss',
    #     tree_method='hist',
    #     n_jobs=-1,
    #     random_state=seed
    # )

    # xgb_model.fit(X_train, y_train)
    # explainer = shap.Explainer(xgb_model)

    rf_model = RandomForestClassifier(
        n_estimators=50,
        max_depth=15,
        class_weight="balanced",
        n_jobs=-1,
        random_state=seed
    )

    rf_model.fit(X_train, y_train)
    explainer = shap.Explainer(rf_model)


    shap_sample = X_test.sample(n=1000,random_state=42)
    shap_values = explainer(shap_sample)
    if seed == 42:
        plt.figure(figsize=(9, 6))

        shap.plots.beeswarm(
            # shap_values, UNHASH FOR XGB
            shap_values[:, :, 1],   # FOLLOW FOR RF
            max_display=8,
            show=False,
            plot_size=(6, 4)
        )

        plt.title("SHAP Beeswarm - Binary RF (Seed 42)", fontsize=13)
        plt.xlabel("SHAP value", fontsize=11)
        plt.xticks(fontsize=10)
        plt.yticks(fontsize=10)

        plt.tight_layout()

        plt.savefig("Binary_RF_Beeswarm.png", format="png", dpi=600, bbox_inches="tight", pad_inches=0.15)
        plt.show()
        plt.close()

    # Mean Global Important features

    mean_shap = np.abs(shap_values.values).mean(axis=(0, 2))

    importance_df = pd.DataFrame({
        "Feature": shap_sample.columns,
        "MeanAbsSHAP": mean_shap
    })

    importance_df = importance_df.sort_values(
        by="MeanAbsSHAP",
        ascending=False
    )

    # Store ranking order only
    rankings[seed] = importance_df["Feature"].tolist()

    print(importance_df)

print("\n\nFEATURE RANKINGS ACROSS SEEDS")

for seed, ranking in rankings.items():
    print(f"\nSeed {seed}")
    print(ranking)

#         SRSS

from scipy.stats import spearmanr
from itertools import combinations

# Convert rankings to rank maps

rank_maps = {}

for seed, ranking in rankings.items():
    rank_maps[seed] = {
        feature: rank + 1
        for rank, feature in enumerate(ranking)
    }

# Pairwise Spearman Correlation

pairwise_results = []

for seed1, seed2 in combinations(rankings.keys(), 2):
    features = list(rank_maps[seed1].keys())

    ranks1 = [rank_maps[seed1][f] for f in features]
    ranks2 = [rank_maps[seed2][f] for f in features]

    rho, _ = spearmanr(ranks1, ranks2)

    pairwise_results.append({
        "Seed Pair": f"{seed1} vs {seed2}",
        "Spearman_rho": rho
    })

pairwise_df = pd.DataFrame(pairwise_results)

print()
print("PAIRWISE SPEARMAN CORRELATIONS")
print(pairwise_df)

srss = pairwise_df["Spearman_rho"].mean()

print()
print(f"SRSS = {srss:.4f}")
print()