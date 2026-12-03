# Recent work 2025–2026

Search done on 2 December 2026, before step 1 (see `docs/plan.md`, sections 4.2 and 8). Method: about 40 web search queries (mostly standard, three extended for fresh 2026 work and for direct overlap with the thesis) for each line of section 4.2, for the 12 rows of the section 8 table, and for the thesis itself ("imagination" + generative bench, abstraction instead of noise, ladder of latents without labels, class swap that keeps the style, Morpho-MNIST counterfactuals 2025, generative replay + surprise). A work made it into a table only if I saw its arXiv page (abs/html) or conference page in this session; the year is checked by arXiv ID (25xx/26xx) or by the v1 date. "What they do" is paraphrased from the abstract; full texts were not read. Limitations: search engine coverage is incomplete, especially for preprints from September–November 2026; Google Scholar and Semantic Scholar were not used; I did not search separately for successors of RIMs and MoE. So the list is not complete: it has only the closest works found by this search. Work before 2025 is not counted; one exception is noted separately.

## Section 4.2 lines

### 1. Degradation instead of noise (successors of Cold Diffusion, Inverse Heat Dissipation, Blurring Diffusion)

| Work (year) | Link | What they do | Overlap with the thesis |
|---|---|---|---|
| Warm Diffusion: Blur-Noise Mixture Diffusion Models (2025) | https://arxiv.org/abs/2511.16904 | Jointly control blur and noise ("hot" + "cold" diffusion), denoising is separated from deblurring, analysis of the blur/noise ratio | `none` — hand-crafted degradation without a learned abstraction; but it is a ready recipe for variant 1a (blur + noise at every step) |
| Beyond Blur: A Fluid Perspective on Generative Diffusion Models (2025) | https://arxiv.org/abs/2506.16827 | The forward process is an advection-diffusion PDE with noise; the network learns to invert this operator | `none` — physical hand-crafted degradation, no imagination evaluation |
| A Fourier Space Perspective on Diffusion Models (2025) | https://arxiv.org/abs/2505.11278 | Show that DDPM kills high frequencies before low ones (hence the "coarse to fine" order), and propose a process that corrupts all frequencies equally | `none` — but explains why ordinary diffusion already goes from coarse to fine (an argument for the strength of the baseline) |
| PreSS: Preserving Spectral Structure and Statistics in Diffusion Models (2025) | https://arxiv.org/abs/2512.17873 | The forward process in spectral space leads not to white noise but to an informative Gaussian prior with the structure of the data | `none` — the "essence" here is a statistical prior, not a learned latent |
| One Flow Fits All! Inverse Heat Mean Flow, IHMF (IJCAI 2026) | https://www.ijcai.org/proceedings/2026/106 | Inverse heat dissipation within flow matching/MeanFlow for one-step generation | `none` — hand-crafted degradation, the goal is speed |

### 2. Coarse to fine (successors of VAR and Diffusion Autoencoders, semantic code + details)

| Work (year) | Link | What they do | Overlap with the thesis |
|---|---|---|---|
| FlexTok: Resampling Images into 1D Token Sequences of Flexible Length (2025, ICML) | https://arxiv.org/abs/2502.13967 | A 1D tokenizer with nested dropout orders tokens from coarse to fine; a rectified-flow decoder gives a plausible image from any prefix | `partial` — an ordered code and a stochastic decoder learned without labels, i.e. essentially the mechanism of 1c; but no "imagination" framing and no comparison on I1/I2 |
| "Principal Components" Enable A New Language of Images, Semanticist (2025, ICCV) | https://arxiv.org/abs/2503.08685 | Causal 1D tokens with PCA-like structure: each next one explains less variance; a diffusion decoder takes over the spectral details | `partial` — a label-free learned ladder "essence → details" with stochastic unfolding; the goal is tokenization and FID, not I1/I2 |
| DetailFlow: 1D Coarse-to-Fine AR Generation via Next-Detail Prediction (2025) | https://arxiv.org/abs/2505.21473 | 1D tokens with semantic order, training on increasingly degraded images, AR "next-detail prediction" | `partial` — the ladder is learned, but the order is set by hand-crafted degradation by resolution (closer to 1a/1b); no imagination evaluation |
| Semantics Lead the Way: Semantic-First Diffusion, SFD (2025) | https://arxiv.org/abs/2512.04926 | A semantic latent from a pretrained encoder and a texture latent are noised asynchronously: semantics goes ahead of texture | `none` — semantics comes from an off-the-shelf encoder, the goal is FID and convergence speed |
| Disentangled representations via score-based VAEs, SAMI (2025) | https://arxiv.org/abs/2512.17127 | Combine the diffusion ELBO and the VAE; find factorized semantic latent axes without labels | `partial` — a label-free disentangled latent + diffusion; no ladder of levels and no swap/diversity check |

### 3. A learned ladder of latents (successors of VDVAE / NVAE)

| Work (year) | Link | What they do | Overlap with the thesis |
|---|---|---|---|
| CoFi-UCGen: Coarse-to-Fine Unsupervised Conditional Generation without Label Priors (2026) | https://arxiv.org/abs/2606.05652 | No labels and no pretrained extractors: a coarse code (bit-codes) sets the global semantics, fine attributes are injected into the diffusion layer by layer | `partial` (strong) — a label-free learned "essence" + stochastic unfolding of details + control; but only two levels, evaluated on quality and control accuracy, without I1/I2 and without comparison to SDEdit/VDVAE |
| Iterative Amortized Hierarchical VAE, IA-HVAE (2026) | https://arxiv.org/abs/2601.15894 | Hierarchical VAE: amortized guess + iterative refinement, 35x faster inference | `none` — an engineering improvement of HVAE for inverse problems; usable as a base for a baseline |
| Toward Architecture-Agnostic Local Control of Posterior Collapse in VAEs (2025) | https://arxiv.org/abs/2508.12530 | Local control of posterior collapse, which lowers sample diversity; also tested on a deep VAE (Child, 2020) | `none` — important for a fair VDVAE baseline on I1 |

Outside the window, but closest to variant 1b: Nested Diffusion Models Using Hierarchical Latent Priors (arXiv v1 — December 2024, CVPR 2025), https://arxiv.org/abs/2412.05984. A chain of diffusions generates latents from abstract to detailed; the latents come from a pretrained encoder with limited capacity; unconditional generation outperforms conditional. Overlap `partial`: the ladder is not learned from scratch, no I1/I2 evaluation.

### 4. A learned forward diffusion process (successors of Neural Diffusion Models)

| Work (year) | Link | What they do | Overlap with the thesis |
|---|---|---|---|
| Forward-Learned Discrete Diffusion, FLDD (ICLR 2026) | https://arxiv.org/abs/2605.18204 | A learned non-Markovian forward process for discrete diffusion, trained end-to-end on a variational objective, to sample in fewer steps | `none` — the forward process is learned, but for speed, on discrete data, without an "essence" |
| Learning to Re-Draft: Variational Stackelberg Discrete Diffusion (2026) | https://arxiv.org/abs/2609.35166 | A learned "semantically meaningful" corruption via a leader–follower game; molecules, text, playlists | `none` — closest to a "learned abstract corruption", but discrete and without generation from an essence |
| REPA-E: End-to-End Tuning of VAE with Latent Diffusion (2025, ICCV) | https://arxiv.org/abs/2504.10483 | The VAE and the latent diffusion are trained jointly; without representation alignment the latent collapses | `none` — the space is learned together with the diffusion, but there is no abstraction ladder; useful as a warning about collapse under joint training |

No direct successor of NDM/NFDM for images, where the learned forward process would be an abstraction, was found.

### 5. Ordinary diffusion coarse to fine + swapping the condition mid-generation

| Work (year) | Link | What they do | Overlap with the thesis |
|---|---|---|---|
| Blink of an eye: feature localization in generative models (2025) | https://arxiv.org/abs/2502.00921 | A theory of "critical windows": key features of the output are decided in narrow intervals of generation | `none` — but it grounds the main baseline: a class swap before the window changes the class, after it does not |
| Diffusion Counterfactual Generation with Semantic Abduction (2025) | https://arxiv.org/abs/2506.07883 | Causal mechanisms on diffusion with a semantic latent: counterfactual editing that keeps identity | `partial` — essentially I2 (change one thing, keep the rest), but it needs a causal graph with labelled attributes; datasets are not named in the abstract |
| Training-Free Text-Guided Image Editing with VAR (2025) | https://arxiv.org/abs/2503.23897 | Inversion-free editing in VAR: a cache of the source image tokens + an adaptive mask across scales | `none` — editing inside generation "by scales", without an explicit essence |
| Semantic Granularity Navigation in Image Editing, NaviEdit (2026) | https://arxiv.org/abs/2605.21190 | Decouple edit strength from the noise level and redistribute steps to middle levels, where semantics changes more easily | `none` — improves an SDEdit-type baseline; worth taking into account when choosing the swap moment |

No 2025–2026 work on Morpho-MNIST with a class swap that keeps thickness/slant, checked by a judge, was found.

### Direct queries on the thesis

| Work (year) | Link | What they do | Overlap with the thesis |
|---|---|---|---|
| Imaginative Generative AI: Crossing the Entropy Wall (2026) | https://arxiv.org/abs/2608.09385 | "Imagination" as controlled spectral diversity (von Neumann entropy in embedding space); training-free guidance for DDPM/DDIM | `none` — the same word, but no abstraction and no ladder; their diversity metric is a candidate for a second I1 metric |

No work was found where a label-free learned abstraction ladder is stochastically inverted and compared with conditional diffusion and HVAE on diversity from one essence and on property swaps.

## Section 8 table

### Coarse-to-fine generation
Same as lines 1 and 2 of section 4.2, see above.

### A learned ladder of latents
Same as lines 3 and 4 of section 4.2, see above.

### Editing mid-generation
Same as line 5 of section 4.2, see above.

### World model (JEPA, World Models, Dreamer, Genie)

| Work (year) | Link | What they do | Overlap with the thesis |
|---|---|---|---|
| V-JEPA 2 (2025) | https://arxiv.org/abs/2506.09985 | Self-supervised learning on video without action labels, then an action-conditioned world model for robot planning | `none` — prediction in latent space, no generation from an essence |
| Dreamer 4: Training Agents Inside of Scalable World Models (2025) | https://arxiv.org/abs/2509.24527 | The agent learns "in the imagination" of a world model; diamonds in Minecraft from offline data only | `none` — "imagination" here means RL rollouts, no abstraction ladder |
| Structure Abstraction in a Hippocampal-Entorhinal Inspired World Model (2026) | https://arxiv.org/abs/2605.15733 | A hierarchical world model separates relational structure from episodic scenes and transfers it across contexts | `none` — the abstraction serves prediction; closer to step 4 (I3) |

Genie 3 was not checked separately.

### Thinking in a space, not in words (Coconut, Visual Sketchpad, recurrent depth)

| Work (year) | Link | What they do | Overlap with the thesis |
|---|---|---|---|
| Machine Mental Imagery, Mirage (2025, CVPR 2026) | https://arxiv.org/abs/2506.17218 | A VLM reasons with latent visual tokens instead of generating pixels | `none` — a "mental image" as a latent for reasoning, without inverting abstraction |
| Scaling up Test-Time Compute with Latent Reasoning: Recurrent Depth (2025, NeurIPS) | https://arxiv.org/abs/2502.05171 | A recurrent block that loops in latent space as many times as needed at test time | `none` |

### A shared space for modalities (CLIP, ImageBind, Platonic Representation Hypothesis)

| Work (year) | Link | What they do | Overlap with the thesis |
|---|---|---|---|
| Harnessing the Universal Geometry of Embeddings, vec2vec (2025, NeurIPS) | https://arxiv.org/abs/2505.12540 | Translating embeddings between models without paired data through a shared latent space | `none` — supports the "platonic" hypothesis; no operations and no ladder |

### Iterative core (HRM, TRM, Universal Transformer)

| Work (year) | Link | What they do | Overlap with the thesis |
|---|---|---|---|
| Hierarchical Reasoning Model, HRM (2025) | https://arxiv.org/abs/2506.21734 | Two recurrent modules at different speeds (abstract and detailed), 27M parameters, ARC/Sudoku/mazes | `none` |
| Less is More: Recursive Reasoning with Tiny Networks, TRM (2025) | https://arxiv.org/abs/2510.04871 | One 2-layer network loops to refine the latent and the answer, 7M parameters | `none` |

### Memorising on the fly (Titans, Nested Learning / Hope, fast weights)

| Work (year) | Link | What they do | Overlap with the thesis |
|---|---|---|---|
| Nested Learning: The Illusion of Deep Learning Architectures, Hope (NeurIPS 2025) | https://arxiv.org/abs/2512.24695 | The model as nested optimization problems at different frequencies; Hope is a self-modifying model with continuum memory | `none` |
| ATLAS: Learning to Optimally Memorize the Context at Test Time (2025, ICML 2026) | https://arxiv.org/abs/2505.23735 | Memory optimized at test time over current and past tokens (Omega rule); a development of Titans | `none` — no surprise from imagination |

### Not forgetting (generative replay, DDGR, brain-inspired replay)

| Work (year) | Link | What they do | Overlap with the thesis |
|---|---|---|---|
| Surprise as a Signal for Plasticity and Metacognition (2026) | https://arxiv.org/abs/2606.31495 | One prediction-error signal decides what to write into episodic memory; offline replay ("sleep") consolidates into a slow layer | `partial` (for the second thesis) — surprise + sleep in one system, but the predictor is not generative and there is no imagination |
| Dream2Learn: Structured Generative Dreaming for Continual Learning (2026) | https://arxiv.org/abs/2603.01935 | A frozen diffusion model "dreams" new made-up classes to expand the classifier's feature space | `none` — the generator is separate, the dreams do not replay the past |
| SuRe: Surprise-Driven Prioritised Replay for Continual LLM Learning (2025) | https://arxiv.org/abs/2511.22367 | The most "surprising" (high NLL) sequences are put into the replay buffer | `none` — selection by surprise without a generator |

### Identical blocks (RIMs, Thousand Brains, MoE)

| Work (year) | Link | What they do | Overlap with the thesis |
|---|---|---|---|
| Thousand-Brains Systems: Sensorimotor Intelligence for Rapid, Robust Learning (2025) | https://arxiv.org/abs/2507.04494 | Monty — identical "column" modules with voting, fast continual learning on YCB | `none` |

I did not search separately for 2025–2026 successors of RIMs and MoE.

### Router (Shared Global Workspace, MoE routers)

| Work (year) | Link | What they do | Overlap with the thesis |
|---|---|---|---|
| Mixture-of-Recursions (2025, NeurIPS) | https://arxiv.org/abs/2507.10524 | Lightweight routers decide how many times each token passes through a shared stack of layers | `none` — the router controls depth, but not the imagination mode |

### Module exchange (task vectors, LoraHub, model stitching, relative representations)

| Work (year) | Link | What they do | Overlap with the thesis |
|---|---|---|---|
| Improving Relative Representations with Learned Anchors and Whitened Inner Products (2026) | https://arxiv.org/abs/2605.30596 | Learned anchors + an affine-invariant similarity measure transfer information between different architectures almost without loss | `none` |

See also vec2vec in the "A shared space for modalities" row.

## What from "not taken" (4.2) is still not taken

- **(a) A label-free learned abstraction as the basis of imagination, tested on I1–I4** — partly taken. The mechanism already exists: FlexTok, Semanticist, CoFi-UCGen, SAMI (and Nested Diffusion from 2024) learn an ordered "essence → details" code without labels and unfold it stochastically. No framing of "this is imagination" with an I1/I2 test against conditional diffusion with a swap and against HVAE was found. Conclusion for step 1: variant 1c cannot be presented as a new mechanism. FlexTok/Semanticist must be cited, or better, taken as one more baseline or as the base for 1c. The novelty is in the thesis and the bench.
- **(b) One and the same model for imagination, surprise and sleep** — free. Closest are Surprise as a Signal (surprise + sleep, but the predictor is not generative), Dream2Learn (generative "dreams" from a separate frozen diffusion model) and SuRe (selection by surprise without a generator).
- **(c) A ladder shared by several modalities** — free, nothing found. vec2vec and the Platonic Representation Hypothesis give a shared space, but not an abstraction ladder.

**Verdict: the section 3 thesis is still open.**
