##2D GMM from Scratch, Implementing the EM algo  and visualize cluster ellipse converging


import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse


def generate_2D_data(seed=42):
    rng = np.random.default_rng(seed)
    c1 = rng.multivariate_normal([0, 0], [[2.0, 1.2], [1.2, 1.0]], size=200)
    c2 = rng.multivariate_normal([4, 3], [[1.5, -1.0], [-1.0, 1.5]], size=250)
    c3 = rng.multivariate_normal([1, 5], [[0.8, 0.2], [0.2, 2.5]], size=150)
    X = np.vstack([c1, c2, c3])
    rng.shuffle(X)
    return X


def draw_Ellipse(mean, cov, ax, color):
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]

    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    width, height = 2 * 2 * np.sqrt(np.maximum(vals, 1e-8))
    ell = Ellipse(
        xy=mean,
        width=width,
        height=height,
        angle=angle,
        edgecolor=color,
        facecolor="none",
        lw=2.5,
    )
    ax.add_patch(ell)


class GMM2D:
    def __init__(self, k=3, max_iter=50, tol=1e-4, reg_covar=1e-6):
        self.k = k
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar

    def _gaussian_pdf(self, X, mean, cov):
        D = X.shape[1]
        diff = X - mean
        inv_cov = np.linalg.inv(cov)
        det_cov = np.linalg.det(cov)
        norm_const = 1.0 / np.sqrt(((2 * np.pi) ** D) * det_cov)
        exponent = -0.5 * np.sum((diff @ inv_cov) * diff, axis=1)
        return norm_const * np.exp(exponent)

    def _initialize(self, X):
        N, D = X.shape
        rng = np.random.default_rng(0)
        self.pi = np.ones(self.k) / self.k
        self.means = X[rng.choice(N, self.k, replace=False)]
        self.covs = np.array([np.eye(D) for _ in range(self.k)])

    def _e_step(self, X):
        N = X.shape[0]
        weighted_pdfs = np.zeros((N, self.k))

        for k in range(self.k):
            weighted_pdfs[:, k] = self.pi[k] * self._gaussian_pdf(
                X, self.means[k], self.covs[k]
            )

        row_sums = weighted_pdfs.sum(axis=1, keepdims=True) + 1e-12
        return weighted_pdfs / row_sums

    def _m_step(self, X, gamma):
        N, D = X.shape
        N_k = gamma.sum(axis=0) + 1e-12

        self.pi = N_k / N
        self.means = (gamma.T @ X) / N_k[:, np.newaxis]

        for k in range(self.k):
            diff = X - self.means[k]
            weighted_diff = gamma[:, k : k + 1] * diff
            self.covs[k] = (weighted_diff.T @ diff) / N_k[k] + self.reg_covar * np.eye(D)

    def _log_likelihood(self, X):
        N = X.shape[0]
        total_prob = np.zeros(N)

        for k in range(self.k):
            total_prob += self.pi[k] * self._gaussian_pdf(
                X, self.means[k], self.covs[k]
            )

        return np.sum(np.log(total_prob + 1e-12))

    def fit(self, X, snapshot_iters=(0, 1, 3, 10, 25)):
        self._initialize(X)
        self.history_ll = []
        self.snapshots = {}

        for it in range(self.max_iter):
            if it in snapshot_iters:
                self.snapshots[it] = (self.means.copy(), self.covs.copy())

            gamma = self._e_step(X)
            self._m_step(X, gamma)
            ll = self._log_likelihood(X)
            self.history_ll.append(ll)

            if it > 0 and abs(self.history_ll[-1] - self.history_ll[-2]) < self.tol:
                self.snapshots[it] = (self.means.copy(), self.covs.copy())
                print(f"Converged at iteration {it} (LL = {ll:.2f})")
                break


if __name__ == "__main__":
    X = generate_2D_data()
    gmm = GMM2D(k=3, max_iter=50)
    gmm.fit(X, snapshot_iters=(0, 1, 3, 10, 25))

    iters = sorted(gmm.snapshots.keys())
    fig, axes = plt.subplots(1, len(iters), figsize=(4 * len(iters), 4))
    axes = np.atleast_1d(axes)
    colors = ["red", "green", "blue"]

    for ax, it in zip(axes, iters):
        means, covs = gmm.snapshots[it]
        ax.scatter(X[:, 0], X[:, 1], s=10, alpha=0.4, color="gray")
        for k in range(gmm.k):
            draw_Ellipse(means[k], covs[k], ax, colors[k])
        ax.set_title(f"Iteration {it}")

    plt.tight_layout()
    plt.savefig("assets_2/task201_img.png", dpi=150, bbox_inches="tight")
    plt.show()

    plt.figure(figsize=(6, 4))
    plt.plot(gmm.history_ll, marker="o")
    plt.title("EM Log-Likelihood Convergence")
    plt.xlabel("Iteration")
    plt.ylabel("Log-Likelihood")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("assets_2/task201_img2.png", dpi=150, bbox_inches="tight")
    plt.show()
