#  pairing scikit learn PCA and gaussian mix to find anomalies on a telemetry/log dataset.

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.metrics import (classification_report,confusion_matrix,roc_auc_score,average_precision_score,)


#generate data
def generate_telemetry_data(n_normal=3000, n_anomalies=75, seed=42):
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 1, size=(4, 12))
    n1, n2 = n_normal // 3, n_normal // 3
    n3 = n_normal - n1 - n2

    r1 = rng.multivariate_normal([0, 0, 0, 0], np.diag([0.6, 0.5, 0.4, 0.5]), size=n1)
    r2 = rng.multivariate_normal([3, 2, -1, 1], np.diag([1.0, 0.8, 0.7, 0.6]), size=n2)
    r3 = rng.multivariate_normal([-2, 4, 2, -2], np.diag([0.7, 1.2, 0.8, 0.9]), size=n3)

    Z_normal = np.vstack([r1, r2, r3])
    X_normal = Z_normal @ W + rng.normal(0, 0.35, size=(n_normal, 12))
    y_normal = np.zeros(n_normal, dtype=int)

    a1 = rng.normal(loc=5.0, scale=2.5, size=(n_anomalies // 3, 12))
    a2 = rng.normal(loc=-4.5, scale=2.0, size=(n_anomalies // 3, 12))
    a3 = rng.uniform(low=-6.0, high=6.0, size=(n_anomalies - 2 * (n_anomalies // 3), 12))

    X_anom = np.vstack([a1, a2, a3])
    y_anom = np.ones(n_anomalies, dtype=int)  # 1 = anomaly
    X = np.vstack([X_normal, X_anom])
    y = np.concatenate([y_normal, y_anom])
    idx = rng.permutation(len(X))
    return X[idx], y[idx]

def build_anomaly_pipeline(n_components_gmm=3, pca_variance=0.95):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=pca_variance, random_state=42)),
        (
            "gmm",
            GaussianMixture(
                n_components=n_components_gmm,
                covariance_type="full",
                n_init=5,
                reg_covar=1e-6,
                random_state=42,
            ),
        ),
    ])


if __name__ == "__main__":
    X, y = generate_telemetry_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )
    pipe = build_anomaly_pipeline(n_components_gmm=3, pca_variance=0.95)
    pipe.fit(X_train)

    pca_step = pipe.named_steps["pca"]
    print(
        f"PCA compressed {X.shape[1]} features -> {pca_step.n_components_} components "
        f"({pca_step.explained_variance_ratio_.sum():.1%} variance retained)"
    )

    train_log_probs = pipe.score_samples(X_train)
    test_log_probs = pipe.score_samples(X_test)

    threshold = np.percentile(train_log_probs, 2.5)
    y_pred = (test_log_probs < threshold).astype(int)

    anomaly_scores = -test_log_probs
    print(f"\nLog-Density Threshold (2.5th percentile): {threshold:.2f}")
    print(f"ROC-AUC: {roc_auc_score(y_test, anomaly_scores):.4f}")
    print(f"PR-AUC:  {average_precision_score(y_test, anomaly_scores):.4f}\n")
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=["Normal", "Anomaly"]))

    # 4. Visualizations
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Plot 1: First 2 Principal Components showing normal vs. flagged anomalies
    X_test_pca = pipe.named_steps["pca"].transform(
        pipe.named_steps["scaler"].transform(X_test)
    )
    normal_mask = y_pred == 0
    flagged_mask = y_pred == 1
    true_anom_mask = y_test == 1

    axes[0].scatter(
        X_test_pca[normal_mask, 0], X_test_pca[normal_mask, 1],
        s=15, alpha=0.4, color="steelblue", label="Predicted Normal"
    )
    axes[0].scatter(
        X_test_pca[flagged_mask, 0], X_test_pca[flagged_mask, 1],
        s=50, facecolors="none", edgecolors="red", lw=1.5, label="Flagged Anomaly"
    )
    axes[0].scatter(
        X_test_pca[true_anom_mask, 0], X_test_pca[true_anom_mask, 1],
        s=20, marker="x", color="black", label="True Anomaly"
    )
    axes[0].set_title("Test Telemetry in PCA Space (PC1 vs PC2)")
    axes[0].set_xlabel("PC 1")
    axes[0].set_ylabel("PC 2")
    axes[0].legend()

    # Plot 2: Log-density distribution and cutoff threshold
    axes[1].hist(test_log_probs[y_test == 0], bins=40, alpha=0.6, color="steelblue", label="True Normal")
    axes[1].hist(test_log_probs[y_test == 1], bins=25, alpha=0.7, color="crimson", label="True Anomaly")
    axes[1].axvline(threshold, color="black", linestyle="--", lw=2, label=f"Threshold ({threshold:.1f})")
    axes[1].set_title("GMM Log-Likelihood Density Distribution")
    axes[1].set_xlabel("Log-Likelihood (score_samples)")
    axes[1].set_ylabel("Count")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("assets_2/task202_img.png", dpi=150, bbox_inches="tight")
    plt.show()
