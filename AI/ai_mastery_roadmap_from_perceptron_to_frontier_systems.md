# AI Mastery Roadmap: From Perceptron to Frontier Systems - (More of hands-on, and less theory. Check V2 for more theory)

A first-principles, code-first curriculum designed to take you from a single artificial neuron to understanding, building, and deploying modern AI systems.

---

## Core Learning Philosophy

1. **Follow the Dependency Chain:** Every major AI breakthrough exists to solve a concrete limitation of the architecture before it. Never memorize an architecture without understanding *what broke* in the previous one.
2. **Code Raw Before Using Libraries:** Implement every core milestone (perceptron, backpropagation, self-attention, diffusion) in pure NumPy or raw PyTorch tensors before using high-level frameworks.
3. **Pull Math on Demand:** Do not spend 6 months on abstract math before writing code. Learn each mathematical tool the exact week it appears in your implementation.
4. **One Monorepo, Verifiable Artifacts:** Track your mastery in a single Git repository where each folder is a working, reproducible project:
   ```text
   ai-from-scratch/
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

---

## Phase 1: From Single Neuron to Deep Networks (Weeks 1–4)

### The Core Bottleneck
A single perceptron computes $Y = \varphi(\sum W_i X_i + b)$ with a hard step function. It draws one straight line, fails on non-linear data (`XOR`), and has zero gradient almost everywhere.

### What to Learn
* **Perceptron & Linear Classifiers:** Decision boundaries, dot products, bias terms, and the Perceptron Learning Rule.
* **Differentiable Loss & Gradient Descent:** Replacing the step function with Sigmoid, Binary Cross-Entropy loss, and Stochastic Gradient Descent (SGD) to build Logistic Regression.
* **Multi-Layer Perceptrons (MLPs) & Backpropagation:** Stacking hidden layers to warp input space and solve `XOR`; applying the multivariate chain rule across computational graphs.
* **Training Stabilization:** Vanishing/exploding gradients, ReLU/GELU activations, Xavier/He initialization, BatchNorm vs. LayerNorm, Dropout, and AdamW.

### Math to Pull In
* **Linear Algebra:** Dot products, matrix multiplication, transposes, vector norms.
* **Calculus:** Partial derivatives, gradients, and the multivariate chain rule.

### Build From Scratch
* **`01-perceptron-and-logistic`:** Code a perceptron in pure NumPy. Train it on `AND` and `OR`, then prove it fails on `XOR`. Upgrade it to Logistic Regression with gradient descent.
* **`02-autograd-and-mlp`:** Build a scalar automatic differentiation engine (like `micrograd`) in pure Python, then build a 2-layer MLP in NumPy/PyTorch to classify MNIST digits from scratch.

### Key Resources
* Andrej Karpathy — *Neural Networks: Zero to Hero* (Micrograd & Makemore Parts 1–3)
* 3Blue1Brown — *Essence of Linear Algebra* & *Neural Networks* series

---

## Phase 2: Architectures Shaped Like Data (Weeks 5–8)

### The Core Bottleneck
Dense MLPs ignore the spatial structure of images and the sequential structure of text, causing parameter counts to explode and gradients to die in deep stacks.

### What to Learn
* **Convolutional Neural Networks (CNNs):** Spatial inductive bias, sliding weight kernels, stride, padding, receptive fields, and pooling.
* **Residual Connections (ResNets):** Why deep networks degrade without skip connections ($x + F(x)$) and how residual streams preserve clean gradient flow.
* **Embeddings & Sequence Models:** Turning discrete symbols into dense vector spaces (Word2Vec, embedding lookup tables, cosine similarity).
* **Recurrence (RNNs & LSTMs):** Hidden state memory across time, Backpropagation Through Time (BPTT), vanishing gradients over long sequences, and why sequential steps bottleneck GPU parallelism.

### Math to Pull In
* **Linear Algebra:** 2D convolutions as matrix operations, cosine similarity, vector projections.
* **Probability:** Softmax, categorical cross-entropy, perplexity.

### Build From Scratch
* **`03-cnn-and-resnet`:** Implement a 2D convolution layer in NumPy to verify shapes, then train a mini-ResNet in PyTorch on CIFAR-10.
* **`04-rnn-and-embeddings`:** Build a character-level RNN and LSTM in PyTorch to generate names or text, and visualize the learned character embeddings.

### Key Resources
* Paper: *Deep Residual Learning for Image Recognition* (He et al., 2015)
* fast.ai — *Practical Deep Learning for Coders*

---

## Phase 3: Attention, Transformers & LLMs (Weeks 9–14)

### The Core Bottleneck
RNNs compress entire histories into a single fixed-size vector and must process tokens one by one, preventing parallel training at scale.

### What to Learn
* **Self-Attention:** Query ($Q$), Key ($K$), and Value ($V$) projections and scaled dot-product attention:
  $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
* **The Full Decoder-Only Stack:** Byte-Pair Encoding (BPE) tokenization, Positional Encodings (Sinusoidal & RoPE), Causal Masking, Multi-Head Attention, Pre-Norm residual streams, and SwiGLU/MLP feed-forward blocks.
* **Inference & Sampling:** Temperature, Top-$k$, Top-$p$ (nucleus) sampling, and KV-Caching.

### Math to Pull In
* **Information Theory:** Entropy, cross-entropy, KL divergence.
* **Linear Algebra:** Batched tensor matrix multiplication (`einsum`), rotation matrices (for RoPE).

### Build From Scratch
* **`05-mini-gpt`:** Build a BPE tokenizer from scratch, then implement and train a decoder-only GPT model in PyTorch on a text corpus (e.g., TinyShakespeare or TinyStories) with KV-caching for fast generation.

### Key Resources
* Paper: *Attention Is All You Need* (Vaswani et al., 2017)
* Andrej Karpathy — *Let's Build GPT from Scratch* & *Let's Build the GPT Tokenizer*

---

## Phase 4: Classical ML, Probabilistic Thinking & Search (Weeks 15–18)

### The Core Bottleneck
Deep neural networks are often overkill, data-hungry, or suboptimal for structured tabular data, small datasets, and deterministic planning problems.

### What to Learn
* **Classical Supervised & Unsupervised ML:** Decision Trees, Random Forests, Gradient Boosted Decision Trees (XGBoost / LightGBM), SVMs, $k$-Means clustering, and PCA.
* **Evaluation & Generalization:** Bias-variance tradeoff, cross-validation, ROC-AUC, Precision, Recall, F1-score, and calibration.
* **Search & Symbolic AI:** Graph search ($A^*$), Minimax, Alpha-Beta pruning, and Monte Carlo Tree Search (MCTS).

### Math to Pull In
* **Statistics & Probability:** Bayes' theorem, Gaussian distributions, Maximum Likelihood Estimation (MLE), hypothesis testing.
* **Linear Algebra:** Eigenvalues, eigenvectors, Singular Value Decomposition (SVD).

### Build From Scratch
* **`06-classical-ml-and-search`:**
  1. Train an XGBoost/LightGBM model on a messy tabular dataset (e.g., fraud detection or housing prices) and compare it against an MLP.
  2. Implement MCTS for a board game (e.g., Connect Four) to understand tree search.

### Key Resources
* Book: *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (Aurélien Géron)
* Book: *The Hundred-Page Machine Learning Book* (Andriy Burkov)

---

## Phase 5: Continuous Generative Models & Multimodality (Weeks 19–22)

### The Core Bottleneck
Autoregressive next-token prediction works naturally for discrete text, but images, audio, and video live in continuous high-dimensional spaces.

### What to Learn
* **Latent Variable Models:** Autoencoders and Variational Autoencoders (VAEs) — learning compressed continuous latent spaces via the ELBO objective.
* **Diffusion & Flow Matching:** Forward noising processes, learning to predict noise/velocity to reverse corruption, classifier-free guidance (CFG), and Latent Diffusion.
* **Multimodal Architectures:** Vision Transformers (ViT — patching images into tokens), Contrastive Learning (CLIP — aligning text and image vectors), and Vision-Language Models (VLMs).

### Math to Pull In
* **Probability:** Multivariate Gaussians, reparameterization trick, Markov chains, basic differential equations (for flow matching).

### Build From Scratch
* **`07-diffusion-and-multimodal`:** Implement a toy 2D or MNIST Denoising Diffusion Probabilistic Model (DDPM) in PyTorch from scratch, watching pure Gaussian noise resolve into digits.

### Key Resources
* Paper: *Denoising Diffusion Probabilistic Models* (Ho et al., 2020)
* Paper: *An Image is Worth 16x16 Words* (Dosovitskiy et al., 2020)
* Hugging Face — *Diffusion Models Course*

---

## Phase 6: Reinforcement Learning & Post-Training (Weeks 23–28)

### The Core Bottleneck
Pre-training only teaches a model to mimic the distribution of internet text. It does not teach an agent to maximize long-term goals, follow instructions safely, or verify multi-step reasoning.

### What to Learn
* **Core Reinforcement Learning:** Markov Decision Processes (MDPs), Bellman equations, Value Functions ($V$, $Q$), Policy Gradients (REINFORCE), Actor-Critic, PPO, and GRPO.
* **LLM Post-Training Pipeline:**
  1. **Supervised Fine-Tuning (SFT):** Parameter-efficient fine-tuning (LoRA / QLoRA) on curated instruction datasets.
  2. **Preference Alignment:** Reward modeling, RLHF, and Direct Preference Optimization (DPO).
  3. **RL with Verifiable Rewards (RLVR):** Training models on math/code with automated verifiers to incentivize chain-of-thought search and backtracking.

### Math to Pull In
* **Optimization & Probability:** Expectation gradients, advantage estimation, KL-penalized objectives.

### Build From Scratch
* **`08-rl-and-post-training`:**
  1. Implement PPO from scratch in PyTorch to solve a classic control environment (e.g., CartPole or LunarLander).
  2. Fine-tune a small open-weight LLM (e.g., 1B–3B parameters) using LoRA/QLoRA and DPO on a custom task.

### Key Resources
* Book: *Reinforcement Learning: An Introduction* (Sutton & Barto)
* OpenAI — *Spinning Up in Deep RL*
* Hugging Face — *LLM Course* & *Deep RL Course*

---

## Phase 7: AI Systems, Scaling & Applied Engineering (Weeks 29–36)

### The Core Bottleneck
Training and serving frontier models hits physical hardware limits (GPU memory bandwidth, interconnects), while real-world applications fail due to stale knowledge, lack of tools, and unmeasured regressions.

### What to Learn
* **Systems & Inference Mechanics:** Chinchilla scaling laws, Mixture of Experts (MoE), FlashAttention (IO-aware attention), Quantization (BF16, FP8, INT4), Speculative Decoding, and Distributed Training (Data, Tensor, Pipeline Parallelism).
* **Applied AI Engineering:**
  * **Retrieval (RAG):** Chunking strategies, hybrid search (BM25 + dense embeddings), reranking.
  * **Agents & Tool Use:** Structured outputs, Thought-Action-Observation loops, Model Context Protocol (MCP), state management, and guardrails.
  * **Evaluation Harnesses:** Deterministic tests, LLM-as-a-judge rubrics, latency/cost budgeting, and regression tracking.

### Build From Scratch
* **`09-production-ai-system`:** Build an end-to-end agentic application (without heavy orchestration frameworks first) featuring hybrid retrieval, tool calling, structured outputs, and an automated evaluation suite that scores accuracy, latency, and cost on every change.

### Key Resources
* Book: *AI Engineering* (Chip Huyen)
* Paper: *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (Dao et al., 2022)
* Hugging Face — *Agents Course* & *MCP Course*

---

## Mastery Checklist

- [ ] **Phase 1:** Perceptron (`AND`/`OR`/`XOR`), scalar autograd engine, MNIST MLP from scratch.
- [ ] **Phase 2:** 2D Conv in NumPy, mini-ResNet on CIFAR-10, character-level LSTM.
- [ ] **Phase 3:** Custom BPE tokenizer, decoder-only mini-GPT with KV-cache.
- [ ] **Phase 4:** Tabular GBDT benchmark vs. MLP, MCTS game agent.
- [ ] **Phase 5:** Denoising Diffusion loop from scratch.
- [ ] **Phase 6:** PPO agent from scratch, LoRA + DPO fine-tuned open-weight model.
- [ ] **Phase 7:** Production-grade RAG + tool-calling agent with an automated eval harness.
