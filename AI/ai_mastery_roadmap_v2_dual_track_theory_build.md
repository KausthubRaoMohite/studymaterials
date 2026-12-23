# AI Mastery Roadmap v2: From Perceptron to Frontier Systems (Dual-Track: Theory + Build)

A first-principles, pen-and-paper **and** code-first curriculum designed to take you from linear algebra and a single artificial neuron to deriving, building, scaling, and deploying modern AI systems.
*Updated December 2026.*

---

## Core Learning Philosophy

1. **Follow the Dependency Chain:** Every major AI breakthrough exists to solve a concrete limitation of the architecture before it. Do not memorize an architecture without understanding *what broke* in the previous one.
2. **Derive First, Code Raw, Then Use Libraries:** Prove the math on blank paper, implement every core milestone (autograd, backprop, convolutions, self-attention, flow matching, PPO, DPO/GRPO, tiled attention) in pure NumPy or raw PyTorch tensors, and only then graduate to high-level frameworks.
3. **Four Systems Pillars Woven Throughout:**
   * **Data Engineering:** Real models depend heavily on data quality (deduplication, filtering, tokenization fertility, curriculum mixing, and synthetic data), not just architecture tweaks.
   * **Modern Architecture Deltas:** Move explicitly beyond vanilla GPT-2 to modern primitives: **RMSNorm, RoPE, SwiGLU, Grouped-Query Attention (GQA), and Sparse MoE**.
   * **GPU & Memory Mechanics:** Understand *why* code is slow (memory bandwidth vs. FLOPs, arithmetic intensity, activation checkpointing, and custom **Triton** kernels).
   * **Diagnostics & Tinkering:** Structured ablations, gradient/activation logging, and introductory mechanistic interpretability (logit lens, attention head probing) turn every build into a mini research lab.
4. **One Monorepo, Verifiable Artifacts:** Track both theory notes and working code in one Git repository:
   ```text
   ai-from-scratch/
   ├── notes/                         # Handwritten scans or Markdown+LaTeX Feynman Sheets per phase
   ├── 00-math-engine-room/           # SVD animations, optimizer contours, matrix calc checks
   ├── 01-perceptron-and-logistic/
   ├── 02-autograd-and-mlp/
   ├── 03-cnn-and-resnet/
   ├── 04-rnn-and-embeddings/
   ├── 05-mini-gpt/
   ├── 06-classical-ml-and-search/
   ├── 07-diffusion-and-multimodal/
   ├── 08-rl-and-post-training/
   └── 09-production-ai-system/
   ```

### Standardized Project Folder Blueprint
Give every project folder (`01-` through `09-`) the same layout:
```text
05-mini-gpt/
├── README.md          # Bottleneck solved, architecture diagram, final benchmark numbers
├── config.py          # Dataclass hyperparameters (seed, lr, layers, dims)
├── model.py           # Pure, readable from-scratch implementation
├── train.py           # Training loop with logging + checkpointing
├── tests/             # Shape tests, finite-difference grad checks, KV-cache equivalence tests
└── experiments.md     # Log of ablations (e.g., "LayerNorm vs RMSNorm", "MHA vs GQA")
```

---

## The 5-Step Dual-Track Study Loop & Notebook Ritual

Run every major concept through this cycle before advancing:
1. **Derive on Blank Paper (Laptop Closed):** Write the problem statement, make assumptions explicit, and derive the theorem, loss, or gradient step by step until you can reproduce it without notes.
2. **Trace Tiny Numbers by Hand:** Shrink the problem to a $2 \times 2$ matrix, a 2–3 token sequence, or a 3-state MDP. Execute one forward pass, loss, backward pass, and parameter update using only pen, paper, and arithmetic.
3. **Translate Line-for-Line Into Raw Code:** Map each matrix equation straight into NumPy or raw PyTorch tensor ops (no high-level layer wrappers first). Confirm code matches your hand-traced numbers to 4+ decimal places.
4. **Break Your Own Equation:** Predict mathematically what should happen if you remove one term (e.g., $\sqrt{d_k}$, baseline in REINFORCE, KL regularization), then run the ablation to verify it empirically.
5. **Write a "Feynman Sheet" in `notes/`:** At the end of each phase, reconstruct the core derivations on 1–3 pages from memory.

**Weekly Time Split (rule of thumb):** ~35% pen & paper (proofs and hand traces), ~45% raw coding & gradient verification, ~20% tinkering, ablations, and notes.

**Notebook Layout (4 Boxes per Topic):**
1. Statement & Assumptions
2. Full Derivation (no skipped steps)
3. Tiny Hand-Worked Example
4. Code Equivalence / Failure Mode (exact file and line reference in `ai-from-scratch/`)

---

## Phase 0: The Pen-and-Paper Engine Room (Weeks 1–5)
*Run Phase 0 standalone before Phase 1 for a clean launch, or pair one math block per week alongside Phase 1 so you write ML code immediately.*

### Linear Algebra (The Geometry of Tensors)
* **Paper & Pen:** Vector spaces, linear independence, rank, null/column space, Fundamental Theorem of Linear Algebra, orthogonal projections $P = A(A^TA)^{-1}A^T$, eigenvalues/eigenvectors, Spectral Theorem ($A = Q\Lambda Q^T$ for symmetric matrices), positive semi-definite (PSD) matrices, **Singular Value Decomposition** ($A = U\Sigma V^T$), Frobenius and spectral norms.
* **Hand Exercise:** Diagonalize a $2 \times 2$ symmetric matrix, compute the SVD of a $2 \times 3$ matrix by hand, and sketch how $V^T$ rotates, $\Sigma$ stretches, and $U$ rotates the unit circle into an ellipse.
* **Code Check:** Animate those three SVD steps on a 2D point cloud in NumPy and compress a grayscale image to rank-$k$.

### Multivariate & Matrix Calculus (How Loss Moves)
* **Paper & Pen:** Partial derivatives, Jacobian matrices, Hessian matrices (curvature and saddle points), Taylor expansions (1st and 2nd order), and Lagrange multipliers. Practice differential-form matrix calculus ($df = \text{tr}(G^T dX)$) to derive $\nabla_x (a^T x) = a$, $\nabla_x (x^T A x) = (A + A^T)x$, $\nabla_W \|XW - Y\|_F^2 = 2X^T(XW - Y)$, and the softmax Jacobian $\text{diag}(p) - pp^T$.
* **Hand Exercise:** Use a 1st-order Taylor expansion to prove $-\nabla f$ is the steepest descent direction, and a 2nd-order expansion to show why gradient descent on a quadratic with Hessian largest eigenvalue $L$ diverges if learning rate $\eta > 2/L$.

### Probability, Statistics & Information Theory
* **Paper & Pen:** Conditional probability, Bayes' rule, law of total expectation/variance, Bernoulli/Categorical/Multivariate Gaussian distributions, **MLE & MAP estimation**, **Jensen's inequality**, Shannon entropy $H(P)$, cross-entropy $H(P, Q)$, and KL divergence $D_{\text{KL}}(P \| Q)$.
* **Hand Exercise:** Derive the closed-form MLE of $\mu$ and $\sigma^2$ for a Gaussian; prove MSE = Gaussian MLE and cross-entropy = Categorical MLE; prove L2 = Gaussian prior and L1 = Laplace prior; prove **Gibbs' inequality** ($D_{\text{KL}}(P \| Q) \ge 0$).

### Optimization & Conditioning
* **Paper & Pen:** Convexity, condition number $\kappa = \lambda_{\max}/\lambda_{\min}$, momentum/heavy-ball recurrence, Newton's method ($x_{t+1} = x_t - H^{-1}\nabla f$), and diagonal adaptive scaling (RMSProp/AdamW).
* **Code Check:** Implement GD, Momentum, RMSProp, and AdamW from scratch on $f(x, y) = x^2 + 50y^2$ and the Rosenbrock function, plotting trajectories over contour lines.

**Project Folder:** `00-math-engine-room/`

---

## Phase 1: From Single Neuron to Deep Networks (Weeks 1–4)

### The Core Bottleneck
A single perceptron computes $Y = \varphi(\sum W_i X_i + b)$ with a hard step function. It draws one hyperplane, fails on non-linear data (`XOR`), and has zero gradient almost everywhere.

### Theory: Paper & Pen Derivations
* **Perceptron Convergence Theorem:** Prove that on linearly separable data with radius $R = \max \|x_i\|$ and margin $\gamma$, the Perceptron makes at most $(R/\gamma)^2$ mistakes.
* **Impossibility of `XOR`:** Write the four linear inequalities for $w_1 x_1 + w_2 x_2 + b$ and derive the algebraic contradiction directly.
* **Logistic Regression & Softmax Cancellation:** Prove $\sigma'(z) = \sigma(z)(1 - \sigma(z))$ and show why Sigmoid + BCE and Softmax + Cross-Entropy both simplify to $\frac{\partial L}{\partial z} = p - y$.
* **Linear Layer Matrix Backprop:** For $Y = XW + b$ ($X \in \mathbb{R}^{B \times D_{\text{in}}}$, $W \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$) and upstream gradient $G = \frac{\partial L}{\partial Y}$, derive via differentials:
  $$\frac{\partial L}{\partial X} = G W^T, \qquad \frac{\partial L}{\partial W} = X^T G, \qquad \frac{\partial L}{\partial b} = \mathbf{1}^T G$$
* **BatchNorm & LayerNorm Backward:** Differentiate through batch mean $\mu_B$ and variance $\sigma_B^2$ by hand to master multi-path chain rules.
* **Variance Preservation (Xavier & He Init):** Derive $\text{Var}(W) = 1/n_{\text{in}}$ (or $2/(n_{\text{in}} + n_{\text{out}})$) for linear/tanh layers and $\text{Var}(W) = 2/n_{\text{in}}$ for ReLU.
* **AdamW Bias Correction:** Use the geometric series sum to prove $\mathbb{E}[m_t] = (1 - \beta_1^t)\mathbb{E}[g]$ (explaining $1/(1 - \beta_1^t)$), and show algebraically why decoupled weight decay differs from adding $\frac{\lambda}{2}\|w\|^2$ to the loss under adaptive scaling.

### Hand Trace Exercise
Take a 2-input, 2-hidden (ReLU), 1-output (Sigmoid) network with small decimal weights. Execute the full forward pass, BCE loss, every partial derivative back to layer 1, and one SGD update by hand.

### Week-by-Week Build Plan
* **Week 1 — Linear Models & Loss Landscapes:** Code the Perceptron Learning Rule in NumPy on `AND`/`OR`, plot the boundary, prove `XOR` failure. Upgrade to Sigmoid + BCE Logistic Regression with SGD.
* **Week 2 — Scalar Autograd (`micrograd`-style):** Build a `Value` class supporting `+`, `*`, `**`, `exp`, `tanh`, and `ReLU` with topological sort for `.backward()`. Check every gradient against centered finite differences: $\frac{f(x+\epsilon) - f(x-\epsilon)}{2\epsilon}$.
* **Week 3 — Vectorized NumPy MLP:** Build manual forward and backward passes for `Linear`, `ReLU`, `BatchNorm`/`LayerNorm`, and `CrossEntropyLoss` (using the **log-sum-exp trick**). Train on MNIST.
* **Week 4 — Training Stabilization & PyTorch Transition:** Re-implement on MNIST in PyTorch with Kaiming/He init, BatchNorm vs. LayerNorm, Dropout, weight decay, and AdamW.

### Gotchas & Tinker Lab
* Subtract `max(x)` before `exp(x)` to avoid `NaN` overflow; log the percentage of dead ReLUs.
* Initialize all weights to `0.0` to observe symmetry breaking failure.
* Plot activation/gradient histograms across a 10-layer MLP for $\mathcal{N}(0, 1)$, $\mathcal{N}(0, 0.01)$, and He init.

### Exit Criteria
* Scalar autograd matches PyTorch `.grad` to `< 1e-6` error.
* Pure-NumPy MLP reaches **>97% test accuracy on MNIST**.

**Project Folders:** `01-perceptron-and-logistic/`, `02-autograd-and-mlp/`
**Key Resources:** Andrej Karpathy (*Neural Networks: Zero to Hero* — Micrograd & Makemore Parts 1–3); 3Blue1Brown (*Essence of Linear Algebra*, *Neural Networks*).

---

## Phase 2: Architectures Shaped Like Data (Weeks 5–8)

### The Core Bottleneck
Dense MLPs ignore the spatial structure of images and sequential structure of text, causing parameter counts to explode and gradients to degrade in deep stacks.

### Theory: Paper & Pen Derivations
* **Convolution Structure & Equivariance:** Prove why 2D convolution is a sparse doubly block-circulant matrix multiply. Derive output size $\lfloor\frac{H + 2p - k}{s}\rfloor + 1$ and receptive field recurrence $r_l = r_{l-1} + (k_l - 1)j_{l-1}$, where jump $j_l = j_{l-1} s_l$.
* **Conv2D Backward Pass:** Prove $\frac{\partial L}{\partial X}$ is a transposed convolution of $dY$ with the $180^\circ$-flipped kernel, and $\frac{\partial L}{\partial K}$ is a correlation of $X$ with $dY$.
* **ResNet Gradient Highway:** For $x_L = x_l + \sum_{i=l}^{L-1} F(x_i, W_i)$, derive $\frac{\partial L}{\partial x_l} = \frac{\partial L}{\partial x_L}\left(1 + \frac{\partial}{\partial x_l}\sum_{i=l}^{L-1} F(x_i, W_i)\right)$.
* **Skip-Gram & Implicit PMI:** Derive the Word2Vec negative-sampling (SGNS) gradient and prove optimal dot products recover shifted Pointwise Mutual Information (PMI).
* **RNN Vanishing Gradients vs. LSTM Highway:** Expand $\frac{\partial h_T}{\partial h_1} = \prod_{t=2}^T \text{diag}(1 - h_t^2)W_{hh}$ and bound its norm with $\sigma_{\max}(W_{hh})$. Compare with $\frac{\partial c_t}{\partial c_{t-1}} \approx f_t$.

### Hand Trace Exercise
Convolve a $4 \times 4$ input with a $3 \times 3$ kernel (stride 1, pad 0), then compute $dK$ and $dX$ by hand given a $2 \times 2$ upstream gradient matrix.

### Week-by-Week Build Plan
* **Week 5 — Convolutions from Scratch:** Implement `im2col` Conv2D forward and backward in pure NumPy. Verify parity with `torch.nn.Conv2d`.
* **Week 6 — Deep Vision & Residual Streams:** Train a plain 18-layer CNN on CIFAR-10 and compare its training loss to a 6-layer CNN (degradation problem). Add skip connections ($y = x + F(x)$) and projection shortcuts to build a mini-ResNet.
* **Week 7 — Embeddings & Language Modeling Basics:** Build a Bengio-style MLP character/word LM with a learned embedding lookup table `E[idx]`. Verify equivalence to one-hot $\times$ linear matrix.
* **Week 8 — Recurrence (RNN & LSTM):** Code vanilla RNN and LSTM cells (forget, input, output gates) using only `torch.matmul` and elementwise ops (no `nn.LSTM`). Train on character text with gradient clipping (`clip_grad_norm_`).

### Gotchas & Tinker Lab
* Call `model.eval()` for BatchNorm inference; use `.detach()` for Truncated BPTT.
* Visualize first-layer $3\times 3$ filters and 2D PCA/t-SNE character embeddings.
* Benchmark CNN/MLP vs. LSTM wall-clock speed at sequence length 256.

### Exit Criteria
* Mini-ResNet hits **~85–88%+ on CIFAR-10** (with basic random crop/flip augmentation).
* Raw-tensor LSTM generates coherent pronounceable names with lower perplexity than a bigram baseline.

**Project Folders:** `03-cnn-and-resnet/`, `04-rnn-and-embeddings/`
**Key Resources:** Paper: *Deep Residual Learning for Image Recognition* (He et al., 2015); fast.ai (*Practical Deep Learning for Coders*).

---

## Phase 3: Attention, Transformers & Modern LLMs (Weeks 9–14)

### The Core Bottleneck
RNNs compress entire histories into a fixed-size state and process tokens sequentially, preventing parallel training at scale.

### Theory: Paper & Pen Derivations
* **Why $1/\sqrt{d_k}$ Matters:** For i.i.d. zero-mean, unit-variance $q, k \in \mathbb{R}^{d_k}$, prove $\mathbb{E}[q^T k] = 0$ and $\text{Var}(q^T k) = d_k$. Show how unscaled dot products push softmax into saturation with tiny Jacobian entries.
* **Full Scaled Dot-Product Attention Backward:** Given $S = QK^T/\sqrt{d_k}$, $P = \text{softmax}(S)$, $O = PV$, derive:
  $$dV = P^T dO, \quad dP = dO V^T, \quad dS = P \odot \bigl(dP - \text{rowsum}(P \odot dP)\bigr)$$
  $$dQ = \frac{dS K}{\sqrt{d_k}}, \qquad dK = \frac{dS^T Q}{\sqrt{d_k}}$$
* **RoPE Relative-Position Proof:** Using 2D rotation matrix $R(m\theta)$ (or $e^{im\theta}$), prove $\langle R(m\theta)q, R(n\theta)k \rangle = q^T R((n-m)\theta) k$ so scores depend strictly on relative offset $n - m$. Inspect the geometric frequency spectrum $\theta_j = 10000^{-2j/d}$.
* **Parameter, FLOPs & KV-Cache Accounting:** Count every weight matrix in a modern block (RMSNorm, GQA $W_Q/W_K/W_V/W_O$, SwiGLU $W_{\text{gate}}/W_{\text{up}}/W_{\text{down}}$). Derive the standard training FLOPs rule of thumb $\approx 6ND$ ($2ND$ forward + $4ND$ backward) and KV-cache memory:
  $$\text{KV Bytes} = 2 \times B \times L \times n_{\text{kv}} \times d_h \times S \times \text{bytes/elem}$$
* **Entropy, Perplexity & Temperature:** Connect cross-entropy loss (nats vs. bits via $\div \ln 2$) to language entropy rate, show $\text{PPL} = e^L$ acts as an effective branching factor, and evaluate $\lim_{T \to 0^+}$ and $\lim_{T \to \infty}$ of $\text{softmax}(z / T)$.

### Hand Trace Exercise
Choose a 3-token sequence with $d_k = 2$ and small integer $Q, K, V$ matrices. Apply the upper-triangular $-\infty$ causal mask and compute exact softmax weights and output $O$ by hand.

### Week-by-Week Build Plan
* **Week 9 — Tokenization & Data Pipelines:** Code BPE from scratch (UTF-8 bytes, regex pre-tokenization, special tokens like `<|endoftext|>`) and inspect tokenization fertility. Build a memory-mapped (`np.memmap`) binary dataloader with sequence packing. Explore basic pretraining data deduplication/filtering concepts.
* **Week 10 — Self-Attention & Causal Masking:** Build single-head and multi-head scaled dot-product attention using `torch.einsum` or reshaped `bmm` with causal masking. Verify manual backward equations against PyTorch autograd.
* **Week 11 — Vanilla GPT-2 Training Loop:** Assemble Pre-Norm Transformer blocks with cosine LR decay + linear warmup, gradient accumulation, and `torch.amp.autocast(dtype=torch.bfloat16)`. Train on TinyShakespeare or TinyStories.
* **Week 12 — Modern Architecture Upgrades:** Refactor GPT-2 into a modern Llama/Qwen-style stack by swapping in:
  * **RMSNorm** (drops mean-centering for speed)
  * **RoPE** applied to $Q$ and $K$
  * **SwiGLU** FFN blocks ($\text{SiLU}(xW_1) \odot xW_3$)
  * **Grouped-Query Attention (GQA)** to shrink KV-cache memory
* **Week 13 — Fast Inference & Sampling:** Implement a **KV-Cache** from scratch (separating *prefill* from *decode*). Add Temperature, Top-$k$, Top-$p$ (nucleus), and Repetition Penalty sampling.
* **Week 14 — Tinkering & Mini-Interpretability:** Probe your trained TinyStories model.

### Gotchas & Diagnostics
* **Weight Tying & Residual Scaling:** Tie input embeddings and LM head weights (`lm_head.weight = wte.weight`) when appropriate. Scale residual projection init by $1/\sqrt{2N}$ ($N$ layers) to stabilize variance.
* **KV-Cache Off-by-One Bugs:** With RoPE + KV-cache, apply rotary embeddings using the absolute position offset (`past_len`), not `0`.

### Tinker Lab
* **Logit Lens:** Project each intermediate residual stream state directly through final `RMSNorm` + `lm_head` to watch predictions sharpen across layers.
* **GQA vs. MHA Benchmark:** Measure VRAM usage and tokens/sec at context length 2048 for MHA vs. 4:1 GQA.
* **MoE Drop-in:** Replace the SwiGLU FFN with a 4-expert Sparse Mixture of Experts (top-2 routing + load-balancing auxiliary loss).

### Exit Criteria
* 15M–50M parameter modern-architecture LLM trained on TinyStories producing coherent multi-paragraph stories.
* Manual Attention backward matches PyTorch autograd; KV-cached token-by-token decoding matches full prefill to `< 1e-5` and typically yields **3x–5x+ decode speedup**.

**Project Folder:** `05-mini-gpt/`
**Key Resources:** Paper: *Attention Is All You Need* (Vaswani et al., 2017); Andrej Karpathy (*Let's Build GPT from Scratch* & *Let's Build the GPT Tokenizer*); **Stanford CS336: Language Modeling from Scratch** (Spring 2026 — lectures & assignments).

---

## Phase 4: Classical ML, Statistical Learning Theory & Search (Weeks 15–18)

### The Core Bottleneck
Deep neural networks are often overkill, data-hungry, or suboptimal for structured tabular data, small datasets, and deterministic planning problems.

### Theory: Paper & Pen Derivations
* **Bias-Variance Decomposition:** From $\mathbb{E}[(y - \hat{f}(x))^2]$ with $y = f(x) + \epsilon$, derive the split into $\text{Bias}^2 + \text{Var} + \sigma_\epsilon^2$.
* **OLS, Ridge & Spectral Shrinkage:** Derive normal equations $\hat{w} = (X^T X)^{-1} X^T y$. Show how Ridge $(X^T X + \lambda I)$ handles $d > n$ and, via $X = U\Sigma V^T$, shrinks singular direction $i$ by $\frac{\sigma_i}{\sigma_i^2 + \lambda}$.
* **SVMs & Kernel Trick (Convex Duality):** Formulate max-margin primal, build Lagrangian with $\alpha_i \ge 0$, set derivatives w.r.t. $w, b$ to zero, and derive the dual showing dependence solely on inner products $x_i^T x_j$.
* **PCA = Max Variance = Min Reconstruction Error:** Maximize $v^T \Sigma v$ subject to $\|v\| = 1$ via Lagrange multipliers to obtain $\Sigma v = \lambda v$; connect to SVD of centered $X$.
* **XGBoost 2nd-Order Tree Math:** Expand loss to 2nd order in leaf $j$, differentiate w.r.t. leaf weight $w_j$, and derive $w_j^* = -\frac{G_j}{H_j + \lambda}$ and optimal score $-\frac{1}{2}\frac{G_j^2}{H_j + \lambda}$.
* **Generalization & Search Theory:** Trace Hoeffding's inequality intuition behind **UCB1** ($Q/N + c\sqrt{\ln N_{\text{parent}} / N}$) in MCTS; contrast classical bias-variance / VC-dimension curves with modern double descent.

### Hand Trace Exercise
Compute one split decision (Gini impurity or XGBoost gain) on a 4-row table by hand, then trace 4 iterations of MCTS (Select → Expand → Simulate → Backpropagate) on a tiny Tic-Tac-Toe state tree.

### Week-by-Week Build Plan
* **Week 15 — Trees & Gradient Boosting from Scratch:** Code Ridge, a CART Decision Tree regressor/classifier (Gini/MSE splits), and a ~50-line 2nd-order Gradient Boosting loop in pure NumPy.
* **Week 16 — Tabular Mastery & Feature Engineering:** Build leak-free `StratifiedKFold` pipelines with LightGBM/XGBoost on an imbalanced dataset (e.g., credit card fraud or IEEE-CIS), adding target encoding, SHAP interpretability, and calibration (Platt scaling / isotonic regression). Benchmark against a PyTorch Tabular MLP.
* **Week 17 — Unsupervised Learning & Dimensionality Reduction:** Code $k$-Means++ and PCA (via SVD) from scratch in NumPy; cluster and compress embeddings from your Phase 3 model.
* **Week 18 — Search & Planning:** Code Minimax with Alpha-Beta pruning, then **Monte Carlo Tree Search (MCTS)** (UCB1/PUCT) for Connect Four.

### Tinker Lab
* **Mini-AlphaZero:** Plug a tiny 3-layer PyTorch policy+value network into your MCTS Connect Four engine and run self-play to see how neural intuition + search outperforms either alone.

### Exit Criteria
* GBDT pipeline outperforms a tuned MLP on tabular PR-AUC/ROC-AUC with SHAP explanations.
* MCTS Connect Four agent consistently beats random/greedy bots and human casual play.

**Project Folder:** `06-classical-ml-and-search/`
**Key Resources:** Books: *Hands-On Machine Learning* (Aurélien Géron); *The Hundred-Page Machine Learning Book* (Andriy Burkov); *The Elements of Statistical Learning* (Hastie, Tibshirani & Friedman).

---

## Phase 5: Continuous Generative Models & Multimodality (Weeks 19–22)

### The Core Bottleneck
Autoregressive next-token prediction fits discrete text naturally, whereas images, audio, and video live in continuous high-dimensional spaces.

### Theory: Paper & Pen Derivations
* **VAE & ELBO:** Derive the Evidence Lower Bound from $\log p(x)$ via Bayes' rule + Jensen's inequality (or KL non-negativity):
  $$\log p(x) \ge \mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)] - D_{\text{KL}}\bigl(q_\phi(z|x) \| p(z)\bigr)$$
  Evaluate the Gaussian KL term analytically:
  $$D_{\text{KL}}(\mathcal{N}(\mu, \sigma^2) \| \mathcal{N}(0, 1)) = -\frac{1}{2}\sum_{j}\bigl(1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2\bigr)$$
  Explain why reparameterization $z = \mu + \sigma \odot \epsilon$ enables pathwise gradients through sampling.
* **Energy-Based Models & Score Matching:** Show how taking the score $\nabla_x \log p(x) = -\nabla_x E(x)$ drops the intractable partition function $Z = \int e^{-E(x)}dx$, and connect denoising score matching to predicting $-\epsilon/\sigma$.
* **DDPM Forward Jump & Reverse Posterior:** Prove $q(x_t | x_0) = \mathcal{N}(\sqrt{\bar{\alpha}_t}x_0, (1 - \bar{\alpha}_t)I)$ by induction. Derive $q(x_{t-1} | x_t, x_0)$ via Bayes' rule + completing the square, and simplify the variational bound to $\mathbb{E}[\|\epsilon - \epsilon_\theta(x_t, t)\|^2]$.
* **Flow Matching / Rectified Flow:** Define straight interpolation $x_t = (1 - t)x_0 + t x_1$ (noise $x_0 \to$ data $x_1$) with target velocity $u_t = x_1 - x_0$. Understand why minimizing $\mathbb{E}[\|v_\theta(x_t, t) - (x_1 - x_0)\|^2]$ recovers the marginal velocity field transporting $p_0 \to p_1$.
* **Classifier-Free Guidance (CFG) & InfoNCE:** Derive guidance interpolation $\epsilon_{\text{uncond}} + s(\epsilon_{\text{cond}} - \epsilon_{\text{uncond}})$ from Bayes' rule $\nabla_x \log p(x|c) = \nabla_x \log p(x) + \nabla_x \log p(c|x)$. Inspect how CLIP's symmetric InfoNCE loss bounds mutual information $I(X_{\text{img}}; Y_{\text{text}})$ from below.

### Hand Trace Exercise
Verify the Gaussian KL formula numerically for $\mu = 1, \sigma = 2$ on paper and check one completed DDPM forward + reverse Gaussian step yields the expected mean.

### Week-by-Week Build Plan
* **Week 19 — Autoencoders & VAEs:** Code a Conv-VAE on MNIST/Fashion-MNIST with the reparameterization trick; verify analytical KL matches a Monte Carlo estimate; explore $\beta$-VAE tradeoffs.
* **Week 20 — DDPM & Flow Matching:** Build a tiny U-Net (sinusoidal timestep embeddings) and DDPM noise schedule on 2D Swiss Roll + MNIST. Refactor to **Rectified Flow / Flow Matching** (straight velocity paths) and compare curved DDPM vs. straight Flow ODE trajectories.
* **Week 21 — Conditioning & Sampling Speed:** Add class conditioning and **Classifier-Free Guidance (CFG)** (10–15% label dropout during training). Compare 1000-step DDPM vs. ~20-step DDIM or Euler ODE flow sampling.
* **Week 22 — Vision Transformers (ViT) & CLIP:** Code a ViT ($P \times P$ image patching + linear projection) and a mini-CLIP contrastive loop (symmetric InfoNCE) on a subset of Flickr8k/COCO.

### Gotchas & Tinker Lab
* **Posterior Collapse in VAEs:** If KL drops straight to 0, the decoder is ignoring $z$. Use KL annealing (ramp $\beta$ linearly from `0` to `1`).
* **EMA Weights:** Maintain an Exponential Moving Average (`0.999`–`0.9999`) of model weights for clean diffusion/flow samples.
* Interpolate linearly between two noise vectors $z_A$ and $z_B$ in Flow Matching to morph digits smoothly.
* Sweep CFG guidance scale from `1.0` to `10.0` to inspect the diversity-vs-fidelity curve.

### Exit Criteria
* Scratch Flow Matching / DDPM generates crisp class-conditioned digits in `< 50` steps.
* Mini-CLIP retrieves matching images from text queries.

**Project Folder:** `07-diffusion-and-multimodal/`
**Key Resources:** Papers: *Denoising Diffusion Probabilistic Models* (Ho et al., 2020); *An Image is Worth 16x16 Words* (Dosovitskiy et al., 2020); Hugging Face *Diffusion Models Course*.

---

## Phase 6: Reinforcement Learning & Post-Training (Weeks 23–28)

### The Core Bottleneck
Pre-training teaches a model to mimic text distributions. It does not optimize long-horizon goals, instruction following, or verified multi-step reasoning.

### Theory: Paper & Pen Derivations
* **Bellman Equations & Contraction Proof:** Write Bellman Expectation and Optimality equations for $V$ and $Q$. Prove the Bellman Optimality operator $\mathcal{T}^*$ is a $\gamma$-contraction in $\ell_\infty$ norm ($\|\mathcal{T}^*V_1 - \mathcal{T}^*V_2\|_\infty \le \gamma \|V_1 - V_2\|_\infty$) so Banach's Fixed-Point Theorem gives unique Value Iteration convergence.
* **Policy Gradient Theorem (REINFORCE):** Derive the log-derivative trick:
  $$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\!\left[\sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t | s_t)\,(G_t - b(s_t))\right]$$
  Prove any baseline $b(s_t)$ independent of $a_t$ adds zero bias since $\mathbb{E}_{a \sim \pi}[\nabla_\theta \log \pi(a|s)] = \nabla_\theta \sum_a \pi(a|s) = 0$.
* **GAE & PPO Clipped Surrogate:** Derive $\hat{A}_t^{\text{GAE}(\gamma,\lambda)} = \sum_{l=0}^\infty (\gamma\lambda)^l \delta_{t+l}^V$ spanning $\lambda = 0$ (TD) to $\lambda = 1$ (Monte Carlo). Connect PPO ratio clipping to an approximate KL trust region.
* **The Full DPO Derivation:**
  1. Start from KL-regularized RLHF: $\max_\pi \mathbb{E}[r(x, y)] - \beta D_{\text{KL}}(\pi(y|x) \| \pi_{\text{ref}}(y|x))$.
  2. Rewrite as minimizing $D_{\text{KL}}(\pi \| \pi^*)$ to derive $\pi^*(y|x) = \frac{1}{Z(x)}\pi_{\text{ref}}(y|x)\exp\!\left(\frac{1}{\beta}r(x, y)\right)$.
  3. Solve for $r(x, y) = \beta \log\frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \log Z(x)$.
  4. Substitute into Bradley-Terry $\sigma(r(x, y_w) - r(x, y_l))$ so $\beta \log Z(x)$ cancels identically to produce the DPO loss.
* **LoRA Gradients & GRPO KL Estimator:** Verify $B = 0, A \sim \mathcal{N}(0, \sigma^2)$ in $W_0 + BA$ preserves step-0 output while giving nonzero $\frac{\partial L}{\partial B}$ on step 1. Prove the Schulman $k_3$ KL estimator $r - \log r - 1$ (with $r = \pi_{\text{ref}}/\pi_\theta$) is non-negative pointwise and unbiased for $D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$.

### Hand Trace Exercise
Run 3 sweeps of tabular Value Iteration on a 3-state MDP by hand and verify the max error shrinks by at most $\gamma$ per sweep.

### Week-by-Week Build Plan
* **Week 23 — Tabular RL & DQN:** Code Value Iteration and Q-Learning on FrozenLake, then DQN (Replay Buffer + Target Network) on `CartPole-v1`.
* **Week 24 — Policy Gradients & PPO from Scratch:** Code REINFORCE with baseline, then full **PPO** (GAE, clipped surrogate, entropy bonus, value loss) in ~250 lines of PyTorch to solve `LunarLander-v3` (Gymnasium; solved at avg return ≥ 200 over 100 consecutive episodes).
* **Week 25 — SFT & LoRA Mechanics:** Code a **LoRA** linear wrapper from scratch (`out = W(x) + (x @ A @ B) * (alpha / r)`). Fine-tune a small open-weight model—strong late-2026 Apache 2.0 / MIT local options include **Qwen3.5** (`0.8B`, `2B`, `4B`, `9B` — Apache 2.0), **Gemma 4** (`E2B`, `E4B`, `12B` — Apache 2.0), or **Phi-4-mini-instruct** / **Phi-4** (MIT)—on a curated instruction dataset.
* **Week 26 — Preference Alignment (DPO / SimPO / ORPO):** Code **DPO** loss by hand (verified against a synthetic toy reward model). Compare with **SimPO** (reference-free, length-normalized average log-prob) or **ORPO** (single-stage SFT + preference).
* **Week 27–28 — RLVR, GRPO & DAPO Improvements:** Code **GRPO** (Group Relative Policy Optimization): sample $G$ completions per prompt, score with a deterministic Python verifier (GSM8K math, Countdown game, or unit-tested code), group-normalize rewards for critic-free advantages, and update with KL-regularized policy gradients. Layer in **DAPO** ideas: *Clip-Higher*, *Dynamic Sampling* (drop zero-variance groups), *Token-Level Policy Gradient Loss*, and *Overlong Reward Shaping*.

### Gotchas & Tinker Lab
* **Reward Hacking:** Favor strict binary verifiable rewards where practical and inspect rollouts regularly.
* **Sequence-Level vs. Token-Level Loss:** Long chain-of-thought rollouts under sample-level averaging dilute per-token gradients; DAPO-style token-level normalization fixes this.
* Train a 1.5B–4B base model on the **Countdown game** (combine 4 numbers with arithmetic to hit a target) using pure GRPO + a ~10-line Python verifier. Watch self-correction and backtracking emerge.

### Exit Criteria
* Scratch PPO solves `LunarLander-v3` (avg return ≥ 200 over 100 consecutive episodes).
* LoRA + DPO/GRPO pipeline measurably improves accuracy on a held-out verifiable math/logic eval set.

**Project Folder:** `08-rl-and-post-training/`
**Key Resources:** Book: *Reinforcement Learning: An Introduction* (Sutton & Barto); OpenAI *Spinning Up in Deep RL*; Hugging Face *LLM Course* & *Deep RL Course*; papers: GRPO, DPO, and DAPO (*Decoupled Clip and Dynamic Sampling Policy Optimization*, 2025).

---

## Phase 7: AI Systems, Scaling & Applied Engineering (Weeks 29–36)

### The Core Bottleneck
Training and serving models hit hardware limits (memory bandwidth, interconnects), while deployed applications fail from stale knowledge, missing tools, and unmeasured regressions.

### Theory: Paper & Pen Derivations
* **Roofline Model & Arithmetic Intensity:** Define $I = \text{FLOPs} / \text{HBM Bytes}$ and ridge point $I_{\text{ridge}} = \text{Peak FLOPs} / \text{Peak Bandwidth}$. Compute $I$ for a BF16 linear layer in prefill (large $M$) vs. batch-1 single-token decode ($M = 1$): show why decode collapses near **~1 FLOP/byte** (heavily memory-bandwidth-bound relative to e.g. an RTX 4090's ~164 FLOPs/byte BF16 ridge point or higher datacenter H100-class ridge points).
* **Online Softmax (FlashAttention Math):** Derive the tile recurrence using an unnormalized output accumulator $O$ when a new block arrives with local max $m_{\text{new}}$:
  $$m' = \max(m, m_{\text{new}}), \qquad \ell' = \ell\,e^{m - m'} + \sum_{j \in \text{tile}} e^{x_j - m'}$$
  $$O' = O\,e^{m - m'} + \sum_{j \in \text{tile}} e^{x_j - m'} V_j$$
  Divide $O / \ell$ once at the end, avoiding materialization of the $\mathcal{O}(N^2)$ attention matrix in HBM.
* **Chinchilla Optimal Scaling via Lagrange Multipliers:** Minimize $L(N, D) = E + A N^{-\alpha} + B D^{-\beta}$ subject to $C = 6ND$. Derive $N_{\text{opt}} \propto C^{\frac{\beta}{\alpha + \beta}}$ and $D_{\text{opt}} \propto C^{\frac{\alpha}{\alpha + \beta}}$ ($\approx C^{0.5}$ when $\alpha \approx \beta$).
* **Uniform Quantization & Outlier Math:** For $q = \text{round}(x/s) + z$ and $\hat{x} = s(q - z)$, bound worst-case rounding error at $s/2$, derive uniform-noise SQNR scaling ($\approx 6$ dB/bit), and show how a single outlier inflates $s$ for a tensor—motivating per-channel and group-wise quantization.
* **Speculative Decoding Exactness Proof:** Prove via rejection sampling that accepting draft token $x \sim q(x)$ with probability $\min(1, p(x)/q(x))$ and, on rejection, resampling from $\text{norm}(\max(0, p(x) - q(x)))$ reproduces target distribution $p(x)$ *exactly*.
* **Eval Statistics:** Derive unbiased $\text{pass@}k = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}$; review Wilson/bootstrap confidence intervals, Brier score, and Expected Calibration Error (ECE).

### Week-by-Week Build Plan
* **Week 29 — GPU Performance & Roofline Analysis:** Profile your Phase 3 mini-GPT with `torch.profiler`; calculate MFU (Model FLOPs Utilization) and plot your workload on your GPU's roofline chart.
* **Week 30 — Custom Kernels (Triton):** Write two OpenAI **Triton** kernels: (1) Fused Softmax, and (2) tiled **FlashAttention** forward pass (online softmax). Benchmark against eager PyTorch and `torch.compile`.
* **Week 31 — Quantization & Distributed Training:** Code symmetric INT8/INT4 post-training quantization (per-channel & group-wise) from scratch. Run a 2-GPU (or simulated) **DDP** and **FSDP** script with activation checkpointing.
* **Week 32 — High-Throughput Serving:** Deploy your Phase 6 fine-tuned model via **vLLM** or **SGLang**. Benchmark continuous batching, PagedAttention, prefix caching, and speculative decoding under concurrent load. Verify speculative decoding exactness via a chi-squared test over 100k toy draws.
* **Week 33–34 — Production Retrieval & Agent Architecture (Zero-Framework First):** Build a hybrid RAG + tool-calling agent in raw Python + Pydantic:
  * Hybrid search: BM25 + dense embeddings fused via Reciprocal Rank Fusion (RRF) + cross-encoder reranker.
  * Agent loop: JSON-schema constrained outputs, retry/backoff state machine, sandboxed code execution tool, and an **MCP (Model Context Protocol)** server/client.
* **Week 35–36 — Evaluation Harness & Observability:** Build a deterministic CI/CD eval suite with bootstrap confidence intervals:
  * Retrieval: Recall@k, MRR, NDCG.
  * End-to-end: Task completion rate, tool-call argument accuracy, latency (TTFT & TPOT), cost per query, and calibrated LLM-as-a-judge rubrics anchored to human-labeled golden examples.

### Tinker Lab
* **Mini-Chinchilla Scaling Law Experiment:** Train 4 small model sizes (e.g., 2M, 6M, 18M, 50M params) across fixed compute budgets on your Phase 3 codebase, plot iso-FLOP loss curves, and fit the power law.

### Exit Criteria
* Tiled Triton kernel faster than naive eager PyTorch on target sequence lengths.
* Loaded inference endpoint with measured TTFT/TPOT/throughput benchmarks.
* Versioned zero-framework RAG + MCP agent with automated regression evals and bootstrap CIs.

**Project Folder:** `09-production-ai-system/`
**Key Resources:** Book: *AI Engineering* (Chip Huyen); Paper: *FlashAttention* (Dao et al., 2022); Stanford CS336 (Spring 2026); Hugging Face *Agents Course* & free *MCP Course* (with Anthropic).

---

## Core Pen-and-Paper Resource Stack

| Area | Primary Resource | Why It Fits "Paper + Build" |
| :--- | :--- | :--- |
| **Linear Algebra** | Gilbert Strang — [*Introduction to Linear Algebra*](https://math.mit.edu/~gs/linearalgebra/) (paid book; free samples & solutions) + [MIT 18.06](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) / [18.06SC](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/) (free); Axler — [*Linear Algebra Done Right*](https://linear.axler.net/) (free PDF/HTML) | Geometric intuition for SVD, subspaces, and projections (Axler for deeper proofs). |
| **Matrix Calculus** | Parr & Howard — [*The Matrix Calculus You Need for Deep Learning*](https://explained.ai/matrix-calculus/) ([arXiv PDF](https://arxiv.org/abs/1802.01528), free) | Focused squarely on Jacobian and gradient rules used in backprop. |
| **Probability & Info Theory** | Blitzstein & Hwang — [*Introduction to Probability*](http://probabilitybook.net) (free online; [Stat 110](http://stat110.net) free course); David MacKay — [*Information Theory, Inference, and Learning Algorithms*](http://www.inference.phy.cam.ac.uk/mackay/itila/) ([direct PDF](http://www.inference.phy.cam.ac.uk/mackay/itila/book.pdf), free) | Builds fluency with expectation, Bayes, entropy, and KL divergence. |
| **Math-to-ML Bridge** | Deisenroth, Faisal & Ong — [*Mathematics for Machine Learning*](https://mml-book.github.io/) ([GitHub](https://github.com/mml-book/mml-book.github.io), free PDF) | Connects linear algebra, calculus, and probability directly to PCA, GMMs, and SVMs. |
| **Deep Learning Theory** | Simon Prince — [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/) (free PDF updated Feb 2026); Christopher Bishop — [*PRML*](https://www.microsoft.com/en-us/research/publication/pattern-recognition-and-machine-learning/) (free PDF) & [*Deep Learning: Foundations and Concepts*](https://www.bishopbook.com/) (free online) | Clear diagrams + complete derivations spanning MLPs through diffusion and Transformers. |
| **Classical & Stat Learning** | Hastie, Tibshirani & Friedman — [*The Elements of Statistical Learning*](https://hastie.su.domains/ElemStatLearn/) ([direct PDF](https://hastie.su.domains/ElemStatLearn/printings/ESLII_print12.pdf), free) | Rigorous treatment of bias-variance, boosting, trees, and kernel methods. |
| **RL Theory** | Sutton & Barto — [*Reinforcement Learning: An Introduction*](http://incompleteideas.net/book/the-book-2nd.html) ([direct PDF](http://incompleteideas.net/book/RLbook2020.pdf), free) | Complete derivations of Bellman equations, TD, policy gradients, and control. |
| **Systems & Modern LLMs** | [Vaswani et al.](https://arxiv.org/abs/1706.03762) (Transformer), [Ho et al.](https://arxiv.org/abs/2006.11239) (DDPM), [Dao et al.](https://arxiv.org/abs/2205.14135) (FlashAttention), Karpathy ([*Zero to Hero*](https://karpathy.ai/zero-to-hero.html)), Stanford [CS224N](http://cs224n.stanford.edu/) / [CS336](https://cs336.stanford.edu/) (Spring 2026, [lectures](https://github.com/stanford-cs336/lectures)) — all free | Bridges classical math straight to modern architectures and GPU kernels. |

---

## Hardware, Compute & Tooling Guide

*On-demand pricing fluctuates by provider, region, and cloud tier (December 2026 benchmarks below).*

| Phases | Compute Needed | Recommended Setup |
| :--- | :--- | :--- |
| **Phases 0–2** | CPU or entry GPU | Laptop (Apple Silicon MPS or ~8GB NVIDIA GPU) / Free Colab |
| **Phases 3–5** | 16GB–24GB VRAM | Local RTX 3090/4090/5090, or cloud on-demand (e.g., RunPod Secure Cloud RTX 4090 at **$0.89/hr** as of Dec 2026; Modal offers **$30/mo free compute** per CS336 listing) |
| **Phases 6–7** | 24GB–80GB VRAM (bursts) | Short on-demand A100/H100/B200 sprints for LoRA, GRPO/DAPO, Triton benchmarks, and FSDP |

**Essential Everyday Stack (`ai-from-scratch/`):**
* **Environment & Testing:** `uv` (Python dependency management) + `pytest` (tensor shape, gradient, and KV-cache equivalence unit tests in every folder).
* **Experiment Tracking:** Weights & Biases (`wandb`) or local TensorBoard.
* **Inspection & Debugging:** `einops`, `jaxtyping` (runtime shape annotations), and `torch.profiler`.

---

## Master Dual-Track Checklist

### Phase 0 — Math Engine Room
- [ ] **Theory:** SVD, Spectral Theorem, matrix calculus differentials, Gaussian/Categorical MLE & MAP, Gibbs' inequality, quadratic GD $\eta > 2/L$ bound.
- [ ] **Build:** 2D SVD animation & image compression; GD/Momentum/RMSProp/AdamW contour trajectory plotter (`00-math-engine-room/`).

### Phase 1 — Perceptron, Backprop & MLPs
- [ ] **Theory:** Perceptron convergence bound, XOR contradiction proof, linear/BatchNorm/LayerNorm backward, He/Xavier init variance derivation, AdamW bias correction.
- [ ] **Build:** `AND`/`OR`/`XOR` Perceptron, scalar autograd (`< 1e-6` vs. PyTorch), pure-NumPy MNIST MLP (`>97%` accuracy) (`01-`, `02-`).

### Phase 2 — CNNs, ResNets & Sequence Models
- [ ] **Theory:** Conv2D backward proof, receptive field recurrence, ResNet gradient highway, SGNS→PMI, RNN vanishing bound vs. LSTM cell state highway.
- [ ] **Build:** NumPy `im2col` Conv2D fwd+bwd, mini-ResNet on CIFAR-10 (`~85–88%+`), raw-tensor LSTM character LM (`03-`, `04-`).

### Phase 3 — Transformers & Modern LLMs
- [ ] **Theory:** $1/\sqrt{d_k}$ variance proof, full attention backward, RoPE relative offset proof, $6ND$ FLOPs & KV-cache memory formula.
- [ ] **Build:** Custom BPE tokenizer, modern LLM (RMSNorm, RoPE, SwiGLU, GQA), KV-cache equivalence test + speedup, Logit Lens + MoE tinker lab (`05-mini-gpt/`).

### Phase 4 — Classical ML & Search
- [ ] **Theory:** Bias-variance split, Ridge spectral shrinkage, SVM dual, PCA via Lagrange multiplier, XGBoost 2nd-order leaf score, UCB1/Hoeffding intuition.
- [ ] **Build:** NumPy CART + 2nd-order booster, SHAP-explained GBDT vs. MLP tabular benchmark, MCTS Connect Four + mini-AlphaZero (`06-`).

### Phase 5 — Generative Models & Multimodality
- [ ] **Theory:** ELBO + analytical Gaussian KL, score matching, DDPM forward/reverse Gaussian proof, Flow Matching velocity target, CFG via Bayes' rule.
- [ ] **Build:** Conv-VAE (MC vs. analytic KL), DDPM + Rectified Flow on Swiss Roll/MNIST, ViT + mini-CLIP retriever (`07-`).

### Phase 6 — RL & Post-Training
- [ ] **Theory:** Bellman contraction proof, REINFORCE + zero-bias baseline, GAE, full DPO derivation (partition cancellation), LoRA step-0/1 check, Schulman $k_3$ KL estimator.
- [ ] **Build:** Tabular Value Iteration, scratch PPO solving `LunarLander-v3` (≥200 avg reward), scratch LoRA + DPO/SimPO + GRPO/DAPO Countdown verifier loop (`08-`).

### Phase 7 — Systems, Scaling & Production Engineering
- [ ] **Theory:** Roofline arithmetic intensity, online softmax tile recurrence, Chinchilla Lagrange derivation, quantization SQNR/outlier math, speculative decoding exactness proof, unbiased $\text{pass@}k$.
- [ ] **Build:** GPU roofline plot, Triton fused softmax + tiled FlashAttention fwd, INT8/INT4 quantizer + DDP/FSDP, vLLM/SGLang serving bench, mini-Chinchilla plot, zero-framework hybrid RAG + MCP agent with bootstrap CI evals (`09-`).