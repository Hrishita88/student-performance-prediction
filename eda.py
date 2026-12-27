"""Exploratory charts: score distributions, average score by group, and how the scores relate.

Run: python eda.py
"""

import matplotlib.pyplot as plt
import numpy as np

from data import CATEGORICAL, DATA_PATH, IMAGES, SCORES, TARGET, load_data


def run(data_path=DATA_PATH, images_dir=IMAGES):
    df = load_data(data_path)
    images_dir.mkdir(parents=True, exist_ok=True)

    # 1. How the three scores are spread out
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, col in zip(axes, SCORES):
        ax.hist(df[col], bins=20, color="#4C72B0", edgecolor="white")
        ax.set_title(col.title())
        ax.set_xlabel("Score")
    axes[0].set_ylabel("Students")
    fig.suptitle("Score distributions")
    fig.tight_layout()
    fig.savefig(images_dir / "score_distributions.png", dpi=120)
    plt.close(fig)

    # 2. Average score for each group of each background factor
    fig, axes = plt.subplots(1, len(CATEGORICAL), figsize=(20, 4.5), sharey=True)
    for ax, col in zip(axes, CATEGORICAL):
        means = df.groupby(col)[TARGET].mean().sort_values()
        ax.bar(range(len(means)), means.values, color="#55A868")
        ax.set_xticks(range(len(means)))
        ax.set_xticklabels(means.index, rotation=35, ha="right", fontsize=8)
        ax.set_title(col.title(), fontsize=10)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Mean average score")
    fig.suptitle("Average score by background")
    fig.tight_layout()
    fig.savefig(images_dir / "average_by_group.png", dpi=120)
    plt.close(fig)

    # 3. How strongly the three subject scores move together
    corr = df[SCORES].corr().values
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(corr, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(np.arange(3), labels=[s.title() for s in SCORES], rotation=20)
    ax.set_yticks(np.arange(3), labels=[s.title() for s in SCORES])
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("Correlation between subject scores")
    fig.tight_layout()
    fig.savefig(images_dir / "score_correlation.png", dpi=120)
    plt.close(fig)

    print(f"Rows: {len(df)}")
    print(df[SCORES + [TARGET]].describe().round(1).to_string())
    print("\nMean average score by group:")
    for col in CATEGORICAL:
        print(df.groupby(col)[TARGET].mean().round(1).to_string(), "\n")


if __name__ == "__main__":
    run()
