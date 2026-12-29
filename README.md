# ML Progress Repository

This is a collection of fundamental implementations I made to translate the ML and RL knowledge I acquired from the CS229 lectures on the "Stanford Online" YouTube channel.

## Exercises

- **Exercise 1:** Coding Ridge (L2) regression using NumPy and comparing it with scikit-learn's version using Matplotlib.
- **Exercise 2:** Building a 2D Gaussian Mixture Model and implementing the EM algorithm, visualizing the ellipse plot convergence, and pairing it with scikit-learn PCA to detect anomalies.
- **Exercise 3:** Defining the MDP of a 5x5 GridWorld and comparing the Value Iteration and Policy Iteration algorithms on it.
- **Exercise 4:** Implementing a DQN on the Gymnasium `CartPole-v1` environment.
- **Exercise 5:** Building a scalar-valued reverse-mode autograd engine and a small MLP from scratch in pure Python, training it on a toy dataset, and diagnosing learning-rate overshooting.

## Fundamentals Used

- CS229 ML concepts and theory
- Python: Pure Python (autograd), NumPy, scikit-learn, Matplotlib, Gymnasium, PyTorch

## Repository Structure

```text
ml/
├── 1st_exercise/
│   ├── assets_1/
│   │   └── task102_img.png
│   ├── task101.py
│   └── task102.py
├── 2nd_exercise/
│   ├── assets_2/
│   │   ├── task201_img.png
│   │   ├── task201_img2.png
│   │   └── task202_img.png
│   ├── task201.py
│   └── task202.py
├── 3rd_exercise/
│   └── test301.py
├── 4th_exercise/
│   └── task401.py
├── 5th_exercise/
│   ├── assets_5/
│   │   ├── loss_curve_attemp1.png
│   │   └── loss_curve_attemp2.png
│   ├── autograd.py
│   ├── nn.py
│   └── train.py
├── .gitignore
└── README.md
```

## Details

### Exercise 1

#### Theory: From MLE to MAP & Ridge
- **MLE (Maximum Likelihood Estimation):** Picks parameters $`\theta`$ that maximize the data likelihood $`P(\text{data} \mid \theta)`$ alone. Under Gaussian target noise, this reduces to Ordinary Least Squares (OLS).
- **MAP (Maximum A Posteriori):** Maximizes the posterior probability $`P(\theta \mid \text{data})`$ by incorporating a prior belief via Bayes' rule:

  $`\displaystyle P(\theta \mid \text{data}) \propto P(\text{data} \mid \theta)\,P(\theta)`$

- **Ridge Objective:** Placing a zero-mean isotropic Gaussian prior on the feature weights (excluding the intercept $`\theta_0`$) and taking the negative log-posterior yields the L2-regularized objective:

  $`\displaystyle J(\theta) = \Vert{}X\theta - y\Vert{}_2^2 + \lambda \Vert{}\theta_{1:D}\Vert{}_2^2`$

  *(Here $`\lambda = \sigma^2 / \tau^2`$ balances observation noise variance $`\sigma^2`$ against prior variance $`\tau^2`$.)*

- **Effect on Gradient Descent (Weight Decay):** Minimizing $`J(\theta)`$ with the update rule $`\theta \leftarrow \theta - \alpha \nabla_\theta J(\theta)`$ differentiates the quadratic penalty into a linear pull toward zero on every non-intercept weight ($`j \ge 1`$):

  $`\displaystyle \theta_j \leftarrow (1 - 2\alpha\lambda)\theta_j - \alpha \nabla_{\theta_j}\Vert{}X\theta - y\Vert{}_2^2`$

#### How the Normal Equation Changes

With $`X \in \mathbb{R}^{N \times (D+1)}`$ (rows as samples, columns as features including a leading column of `1`s for the intercept), $`\theta \in \mathbb{R}^{(D+1) \times 1}`$, and target $`y \in \mathbb{R}^{N \times 1}`$:

1. **OLS (unregularized):** Setting $`\nabla_\theta \Vert{}X\theta - y\Vert{}_2^2 = 2X^T(X\theta - y) = 0`$ gives the normal equation:

   $`\displaystyle X^T X\theta = X^T y`$

2. **Ridge (L2-regularized):** Adding $`\lambda\,\theta^T I'\theta`$ adds $`2\lambda I'\theta`$ to the gradient. Setting the total gradient to zero and dividing by $`2`$ gives:

   $`\displaystyle X^T(X\theta - y) + \lambda I'\theta = 0 \implies (X^T X + \lambda I')\theta = X^T y`$

   Solving for $`\theta`$ gives the closed-form Ridge estimate:

   $`\displaystyle \theta = (X^T X + \lambda I')^{-1} X^T y`$

   where $`I'`$ is the $`(D+1) \times (D+1)`$ identity matrix with $`I'_{0,0} = 0`$ so the intercept $`\theta_0`$ is excluded from regularization.

#### Implementation Decisions (`task101.py` & `task102.py`)
- **Bias Augmentation:** Raw feature matrix $`X \in \mathbb{R}^{N \times D}`$ is augmented with a leading column of `1`s to form $`\mathbb{R}^{N \times (D+1)}`$, folding the intercept $`\theta_0`$ into the single matrix solve $`X\theta`$.
- **Unpenalized Intercept ($`I'_{0,0} = 0`$):** Setting the intercept's diagonal entry in $`I'`$ to `0` instead of `1` prevents shrinking the vertical offset toward zero and matches `scikit-learn`'s `Ridge` formulation.
- **Matrix Invertibility:** Adding $`\lambda I'`$ ensures $`(X^T X + \lambda I')`$ is strictly positive definite on the penalized subspace, stabilizing inversion even under collinear features or $`D > N`$.
- **Floating-Point Equivalence:** The $`\sim 6.5 \times 10^{-13}`$ max coefficient delta and $`\sim 2.8 \times 10^{-14}`$ intercept delta against `scikit-learn` (RMSE `57.0451`) reflect IEEE-754 double-precision rounding rather than algorithmic divergence.
- **Learning Curves (`task102.py`):** Evaluates RMSE across increasing training-set sizes $`m`$ to separate high bias (both curves plateau high and close) from high variance (large generalization gap between training and validation error):

  $`\displaystyle \text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^N (\hat{y}_i - y_i)^2}`$

![Learning Curve](1st_exercise/assets_1/task102_img.png)

---

### Exercise 2

#### Mathematical Formulation (`task201.py` & `task202.py`)
- **Multivariate Gaussian PDF** ($`x_i \in \mathbb{R}^D`$, component $`k \in \{1, \dots, K\}`$):

  $`\displaystyle \mathcal{N}(x_i \mid \mu_k, \Sigma_k) = \frac{1}{\sqrt{(2\pi)^D |\Sigma_k|}} \exp\!\left(-\frac{1}{2}(x_i - \mu_k)^T \Sigma_k^{-1} (x_i - \mu_k)\right)`$

- **E-Step (Posterior Responsibilities):**

  $`\displaystyle \gamma_{ik} = P(z^{(i)} = k \mid x_i) = \frac{\pi_k \mathcal{N}(x_i \mid \mu_k, \Sigma_k)}{\sum_{j=1}^K \pi_j \mathcal{N}(x_i \mid \mu_j, \Sigma_j)}`$

- **M-Step (Parameter Updates):** With effective cluster count $`N_k = \sum_{i=1}^N \gamma_{ik}`$:

  $`\displaystyle \pi_k = \frac{N_k}{N}, \qquad \mu_k = \frac{1}{N_k} \sum_{i=1}^N \gamma_{ik} x_i, \qquad \Sigma_k = \frac{1}{N_k} \sum_{i=1}^N \gamma_{ik} (x_i - \mu_k)(x_i - \mu_k)^T + \epsilon I`$

- **Incomplete-Data Log-Likelihood (Monotonically Non-Decreasing via Jensen's Inequality):**

  $`\displaystyle \mathcal{L}(\pi, \mu, \Sigma) = \sum_{i=1}^N \log \left(\sum_{k=1}^K \pi_k \mathcal{N}(x_i \mid \mu_k, \Sigma_k)\right)`$

- **$`2\sigma`$ Confidence Ellipse Geometry:** Constant-density contours satisfy the Mahalanobis quadratic form $`(x - \mu)^T \Sigma^{-1} (x - \mu) = c^2`$. For symmetric $`\Sigma_k = V \Lambda V^T`$ with eigenvalues $`\lambda_1 \ge \lambda_2`$ and major eigenvector $`v_1`$:

  $`\displaystyle \text{width} = 4\sqrt{\lambda_1}, \qquad \text{height} = 4\sqrt{\lambda_2}, \qquad \text{angle} = \mathrm{atan2}(v_{1,y},\, v_{1,x})`$

- **Anomaly Scoring (`task202.py`):** Flags points whose log-density $`\log p(x) = \log \sum_{k=1}^K \pi_k \mathcal{N}(x \mid \mu_k, \Sigma_k)`$ falls below a chosen quantile threshold.

#### Implementation Decisions (`task201.py` & `task202.py`)
- **Covariance Regularization ($`\epsilon I`$):** Adds `reg_covar * np.eye(D)` (`1e-6`) in the M-step, shifting every eigenvalue $`\lambda_j \to \lambda_j + \epsilon`$ so $`|\Sigma_k| = \prod_j \lambda_j > 0`$ and $`\Sigma_k^{-1}`$ never blows up if a cluster collapses onto a point or line.
- **Numerical Guards (`+ 1e-12`):** Small constants are added to E-step row sums, $`N_k`$, and inside `np.log(...)` to prevent divide-by-zero and `log(0)` underflow during finite-precision execution.
- **Symmetric Eigendecomposition for Plotting:** Uses `np.linalg.eigh(cov)` (specialized for symmetric matrices) and clamps eigenvalues with `np.maximum(vals, 1e-8)` before taking `sqrt` to guard against tiny negative floating-point artifacts.
- **Scalar Convergence Criterion:** Convergence is checked strictly via $`|\mathcal{L}_t - \mathcal{L}_{t-1}| < \text{tol}`$ (`1e-4`), not ellipse movement; ellipses are stored as `.copy()` snapshots purely for visual diagnostics.
- **Standardization + PCA Before GMM (`task202.py`):** Telemetry features are standardized before PCA (so large-scale features do not dominate variance) and compressed from 12 correlated dimensions to 5 uncorrelated principal components (95% variance retained), preventing $`O(D^2)`$ covariance instability.
- **PR-AUC over Accuracy (`task202.py`):** Evaluated using PR-AUC (`0.927`, ROC-AUC `0.998`) because severe class imbalance makes raw accuracy and true-negative-dominated metrics misleading.

![GMM Ellipse Convergence](2nd_exercise/assets_2/task201_img.png)
![EM Log-Likelihood Convergence](2nd_exercise/assets_2/task201_img2.png)
![PCA Anomaly Detection](2nd_exercise/assets_2/task202_img.png)

---

### Exercise 3

#### Mathematical Formulation (`test301.py`)
- **Finite MDP:** Defined by the 5-tuple $`(S, A, P, R, \gamma)`$ with $`|S| = 25`$ states, $`|A| = 4`$ actions (`Up, Down, Left, Right`), transition kernel $`P_{s,a}(s') = P(s' \mid s, a)`$ satisfying $`\sum_{s' \in S} P_{s,a}(s') = 1`$, and state reward $`R(s)`$.
- **Value Iteration (Bellman Optimality Backup):** Iterates until $`\Delta = \max_{s \in S} |V_{k+1}(s) - V_k(s)| < \theta`$:

  $`\displaystyle V_{k+1}(s) = R(s) + \gamma \max_{a \in A} \sum_{s' \in S} P_{s,a}(s') V_k(s')`$

  followed by a single greedy policy extraction pass:

  $`\displaystyle \pi^*(s) = \arg\max_{a \in A} \sum_{s' \in S} P_{s,a}(s') V^*(s')`$

- **Policy Iteration:** Alternates until $`\pi_{\text{new}}(s) = \pi(s)`$ for all $`s \in S`$:
  1. **Policy Evaluation (Bellman Expectation):**

     $`\displaystyle V^\pi(s) = R(s) + \gamma \sum_{s' \in S} P_{s,\pi(s)}(s') V^\pi(s') \quad \Longleftrightarrow \quad (I - \gamma P^\pi)V^\pi = R`$

  2. **Policy Improvement:**

     $`\displaystyle \pi_{\text{new}}(s) = \arg\max_{a \in A} \sum_{s' \in S} P_{s,a}(s') V^\pi(s')`$

#### Implementation Decisions (`test301.py`)
- **Decoupled Environment and Discount Factor:** `GridWorld` encapsulates only $`(S, A, P, R)`$; $`\gamma`$ and $`\theta`$ live in `MDP_solver` so one environment instance can be benchmarked across multiple $`\gamma`$ values without rebuilding $`P`$.
- **Flattened State Indexing:** 2D coordinates $`(r, c)`$ map to flat indices $`s = 5r + c`$, storing $`R`$ as shape `(25,)` and $`P`$ as a dense tensor of shape `(25, 4, 25)`.
- **Accumulative Boundary/Wall Bounces:** When an intended or slipped move hits a wall or grid border, its probability mass is *added* (`+=`) to $`P(s, a, s)`$ rather than assigned (`=`), because multiple slip directions in a corner can bounce back into the same state $`s`$.
- **Terminal State Pinning:** Terminal tiles (`G: +10`, `P: -10`, `T: +2`) and walls (`B: 0`) have self-loop $`P(s, a, s) = 1.0`$ so every row sums to `1.0`. Inside the Bellman loops, terminal states are explicitly pinned to $`V(s) = R(s)`$ instead of running the backup (which would otherwise accumulate $`\frac{R(s)}{1 - \gamma}`$).
- **Warm-Started Iterative Policy Evaluation:** `policy_itr` evaluates $`V^\pi`$ iteratively starting from the previous outer round's $`V`$ rather than resetting $`V = 0`$ or solving the $`O(|S|^3)`$ linear system $`(I - \gamma P^\pi)V^\pi = R`$, converging in 4 outer rounds vs. Value Iteration's 30 sweeps at $`\gamma = 0.9, \theta = 10^{-6}`$.

---

### Exercise 4

#### Mathematical Formulation (`task401.py`)
- **Action-Value Function Approximation:** Parameterizes $`Q_\theta(s, a)`$ with an MLP mapping continuous state $`s \in \mathbb{R}^4`$ to action values $`\mathbb{R}^2`$.
- **Bellman TD Target (with Frozen Target Network $`Q_{\theta^-}`$):**

  $`\displaystyle y_i = r_i + (1 - d_i)\,\gamma \max_{a' \in A} Q_{\theta^-}(s'_i, a')`$

- **TD Error & Mini-Batch Objective (Smooth L1 / Huber Loss):** With $`\delta_i = Q_\theta(s_i, a_i) - y_i`$:

  $`\displaystyle \mathcal{L}(\theta) = \frac{1}{B} \sum_{i=1}^B \mathcal{L}_{\text{Huber}}(\delta_i), \qquad \mathcal{L}_{\text{Huber}}(\delta) = \begin{cases} \frac{1}{2}\delta^2 & |\delta| < 1 \\ |\delta| - \frac{1}{2} & |\delta| \ge 1 \end{cases}`$

- **$`\epsilon`$-Greedy Policy & Exponential Decay:**

  $`\displaystyle a_t = \begin{cases} \text{Uniform}(A) & \text{with prob. } \epsilon \\ \arg\max_{a} Q_\theta(s_t, a) & \text{with prob. } 1 - \epsilon \end{cases}, \qquad \epsilon \leftarrow \max(\epsilon_{\min},\, \epsilon \cdot \epsilon_{\text{decay}})`$

- **Target Network Synchronization:**
  - Hard sync (every $`C`$ gradient steps): $`\theta^- \leftarrow \theta`$
  - Polyak soft sync (every gradient step): $`\theta^- \leftarrow \tau\theta + (1 - \tau)\theta^-`$

#### Implementation Decisions (`task401.py`)
- **`terminated` vs. `truncated` Masking:** Stores $`d_i = \text{float}(\text{terminated})`$ rather than `terminated or truncated`. True pole failures zero out the bootstrapped term $`(1 - d_i)\gamma \max_{a'} Q_{\theta^-}(s'_i, a')`$, while 500-step time-limit caps (`truncated=True`) retain their future value estimate.
- **Raw Transition Replay (`collections.deque`):** Stores raw `(s, a, r, s', terminated)` tuples (capacity `10,000`) instead of Q-values (which go stale after every gradient step) and samples uniform mini-batches (`batch_size = 64`) to break temporal correlation.
- **Linear Output Layer:** The MLP (`4 -> 128 -> 128 -> 2`) applies ReLU only after hidden layers; the final layer is linear because Q-values are unbounded real numbers.
- **Target Network Gradient Isolation:** `Adam` optimizes only `online_net.parameters()`, target values $`y_i`$ are computed inside `torch.no_grad()`, and `target_net` is kept in `.eval()` mode so gradients never flow into $`\theta^-`$.
- **Gradient Clipping & Huber Loss:** Combines Smooth L1 loss with global $`L_2`$ gradient norm clipping (`clip_grad_norm_(..., max_norm=1.0)`) rather than raw MSE to bound $`|\Delta \theta_t|`$ against TD-error spikes and prevent catastrophic forgetting.
- **Reward-Based Stopping Criterion:** Unlike tabular GridWorld ($`\Delta < \theta`$), noisy mini-batch TD error does not decay monotonically to zero; training terminates at the episode budget or once the 100-episode rolling average reward reaches $`\ge 475`$.

---

### Exercise 5

#### Mathematical Formulation (`engine.py` & `nn.py`)
- **Reverse-Mode Autodiff (Multivariable Chain Rule):** Every operation builds a node in a directed acyclic graph (DAG). Starting from $`\frac{\partial \mathcal{L}}{\partial \mathcal{L}} = 1`$, backpropagation traverses the graph in reverse topological order and accumulates gradients from every outgoing branch:

  $`\displaystyle \frac{\partial \mathcal{L}}{\partial u} = \sum_{v \in \text{children}(u)} \frac{\partial \mathcal{L}}{\partial v} \frac{\partial v}{\partial u}`$

- **Local Derivative Rules Implemented on `Value`:**
  - Addition ($`z = x + y`$): $`\frac{\partial z}{\partial x} = 1,\; \frac{\partial z}{\partial y} = 1`$
  - Multiplication ($`z = x \cdot y`$): $`\frac{\partial z}{\partial x} = y,\; \frac{\partial z}{\partial y} = x`$
  - Power ($`z = x^n`$): $`\frac{\partial z}{\partial x} = n x^{n-1}`$ (with subtraction and division composed via negation and $`x^{-1}`$)
  - Hyperbolic Tangent ($`z = \tanh(x)`$): $`\frac{\partial z}{\partial x} = 1 - \tanh^2(x)`$
  - ReLU ($`z = \max(0, x)`$): $`\frac{\partial z}{\partial x} = \mathbf{1}_{x > 0}`$

- **Training Objective & Gradient Descent:** Trains a scalar MLP (`3 -> 4 -> 4 -> 1`, 41 parameters) on 4 toy 3D inputs against binary targets $`y \in \{-1, +1\}`$ using squared error loss and vanilla gradient descent:

  $`\displaystyle \mathcal{L} = \sum_{i=1}^{N} (\hat{y}_i - y_i)^2, \qquad p \leftarrow p - \alpha \frac{\partial \mathcal{L}}{\partial p}`$

#### Implementation Decisions (`engine.py` & `nn.py`)
- **Gradient Accumulation (`+=`):** Every local `_backward` closure adds into `.grad` rather than overwriting it, so shared nodes feeding into multiple branches sum their incoming gradients properly instead of clobbering earlier paths.
- **Explicit `zero_grad()` Between Steps:** Because gradients accumulate with `+=`, every training step clears `p.grad = 0.0` before calling `loss.backward()`; skipping this carries gradients over from prior iterations.
- **Detached Loss Logging:** `loss_history` stores plain Python floats (`loss.data`) rather than `Value` objects so old computation graphs are freed instead of staying referenced in memory.

#### Training Notes: The Overshooting Problem
On the first run (`lr = 0.05`, 50 steps, summed squared error), the final predictions didn't sit cleanly on `+1` and `-1`, which initially made it look like a bug in the autograd math. Plotting the loss curve cleared that up immediately: the network learned quickly and dropped near zero, then blew past the minimum and fell into an oscillating sawtooth pattern.

The autograd engine was working fine—the step size was just too large once training reached the steep part of the loss landscape. Along a direction with local curvature $`\lambda_H`$, gradient descent only stays stable while $`\alpha < \frac{2}{\lambda_H}`$; beyond that, each update vaults across the valley floor onto the opposite wall. In some runs, dead ReLUs also cause multiple inputs to collapse to the exact same prediction: when the hidden ReLUs switch off (`0` output and `0` gradient), the linear output neuron simply returns its bias.

![Attempt 1 Loss Curve (Overshooting)](5th_exercise/assets_5/loss_curve_attemp1.png)

Lowering the learning rate (`lr = 0.01`) and increasing the step count to `100` fixed the bounce—the sawtooth disappeared and the loss curve settled smoothly toward zero.

![Attempt 2 Loss Curve (Revised)](5th_exercise/assets_5/loss_curve_attemp2.png)
