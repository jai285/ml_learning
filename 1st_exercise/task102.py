import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.model_selection import learning_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def plot_ridge_learning_curves(X, y, alphas=(1e-3, 100.0)):
    fig, axes = plt.subplots(1, len(alphas), figsize=(12, 5), sharey=True)
    train_sizes = np.linspace(0.15, 1.0, 10)

    for ax, alpha in zip(axes, alphas):
        model = make_pipeline(
            StandardScaler(),
            PolynomialFeatures(degree=2, include_bias=False),
            Ridge(alpha=alpha),
        )

        sizes, train_scores, val_scores = learning_curve(
            model,
            X,
            y,
            train_sizes=train_sizes,
            cv=5,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
        )
        train_rmse = -train_scores
        val_rmse = -val_scores

        train_mean, train_std = train_rmse.mean(axis=1), train_rmse.std(axis=1)
        val_mean, val_std = val_rmse.mean(axis=1), val_rmse.std(axis=1)

        ax.plot(sizes, train_mean, "o-", label="Training RMSE", color="#1f77b4")
        ax.fill_between(
            sizes,
            train_mean - train_std,
            train_mean + train_std,
            alpha=0.15,
            color="#1f77b4",
        )

        ax.plot(sizes, val_mean, "s-", label="Validation RMSE", color="#d62728")
        ax.fill_between(
            sizes,
            val_mean - val_std,
            val_mean + val_std,
            alpha=0.15,
            color="#d62728",
        )

        ax.set_title(f"ridge curve (alpha={alpha}) (Y)")
        ax.set_xlabel("training sets size (X->)")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="upper right")

    axes[0].set_ylabel("RMSE (lower is better)")
    plt.tight_layout()
    plt.savefig("assets_1/task102_img.png", dpi=150, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    X, y = load_diabetes(return_X_y=True)
    plot_ridge_learning_curves(X, y, alphas=(1e-3, 100.0))
