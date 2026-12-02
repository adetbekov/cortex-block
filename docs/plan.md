# cortex-block

A research project about imagination in neural networks: can a small model imagine, not just recognise and repeat patterns.

Version 2. Updated 2 December 2026.

---

## 1. Imagination at the centre

### 1.1. What is meant

Imagination here is not a picture in the head and not a 3D scene. It is a space of meanings where a concept can be grabbed by different handles: colour, shape, sound, smell, word. A screenshot of such a space may look meaningless: the meaning is not in how it looks but in the relations between things.

Examples:
- an integral stops being a substitution rule and becomes an accumulation of area that you can "scroll": what happens if the function is shifted or stretched;
- A/B groups are two clouds. From how they overlap, the effect is visible before the p-value is computed.

Properties of such a space:
1. one for all modalities: a concept can be seen, heard or named, and it is the same thing;
2. structure is preserved: relations in the image repeat relations in the concept;
3. it can be run as a simulator: change something -> see the consequences;
4. axes do not have to be physical: an axis can mean "confidence" or "time until an event".

Working definition of understanding: the ability to answer a "what if" that was not in training. Patterns work only on familiar tasks.

### 1.2. Working hypothesis: imagination is inverting abstraction

An observation from personal experience: over the years you stop seeing details and work "by essence", on autopilot.

- Forward process: remove details step by step until only the essence is left.
- Reverse process (imagination): unfold specifics from the essence, slightly different each time.

In form this is like diffusion, except the destruction is not by noise but by moving to abstraction.

Humans have two modes: a cheap automatic one for the familiar, and detailed imagination when something does not add up. A model should have both too, plus a mechanism for switching between them.

---

## 2. What "the model imagines" means: four abilities

This is the foundation of the project. Every part of the system (blocks, router, memory, sleep) is judged by one question: does it improve these abilities.

| | Ability | How to test | First seen |
|---|---|---|---|
| I1 | Unfold many different plausible variants from one essence | plausibility by a judge classifier + diversity within one essence | step 1 |
| I2 | Change one property without breaking the rest | swap the essence (class) and check that the style is kept; change the style and check that the class is kept | step 1 |
| I3 | Answer "what if": change something at the level of the essence and get consistent consequences | a world with simple rules, intervention -> check the consequences against the rules, on chains longer than in training | step 4 |
| I4 | One essence unfolds into different modalities | essence from sound -> image, essence from image -> sound | step 5 |

Precondition for all four: the output is plausible. Diversity out of garbage is worth nothing.

The set of these tests with fixed data, judges and metrics is called the "imagination bench" from here on. It is built once and used in every step.

---

## 3. Central thesis

**A model trained to invert a learned abstraction imagines better (on I1 and I2) than generative models of the same size trained differently: conditional diffusion with the condition swapped mid-generation, and a hierarchical VAE.**

The thesis is refuted if:
- on I2 the model is not better than both baselines at equal plausibility;
- and on I1 it is not better than either of them.

Second thesis, tested after the first:

**The same model, without changes, also covers two more roles: it gives a surprise signal (imagined diverged from real -> remember it) and replays of the past during sleep. And it does so no worse than a standard pipeline with the same number of parameters.**

Refuted if selection by surprise is no better than simple selection methods, or the single model clearly loses to the standard pipeline (steps 2-3).

---

## 4. How imagination works (formally)

### 4.1. The abstraction ladder

- A ladder of representations x = z_0 -> z_1 -> ... -> z_T. Each next level carries less information about x; z_T is the essence.
- Forward process A_t: z_{t-1} -> z_t. Three options:
  - **hand-crafted**: blurring, downscaling, loss of contrast. This is a setup check, not novelty;
  - **learned, with a label on top**: levels of a hierarchical encoder, z_T tied to a class embedding;
  - **learned, without labels**: z_T is a small latent the model finds by itself. This is imagination in the full sense: the essence is a learned image, not "the digit 7".
- Reverse process: a model p(z_{t-1} | z_t), necessarily stochastic: one z_t maps to many z_{t-1}.
- Loss: at each level, reconstruct z_{t-1} from z_t plus noise, by analogy with diffusion.

Why the label-free option matters: if the top is just a class label, the model degenerates into a conditional generator, i.e. it draws to order instead of imagining. Check: a linear probe should read the class from z_T, but z_T must not be just the label.

### 4.2. Closest relatives

- **Degradation instead of noise:** Cold Diffusion, Inverse Heat Dissipation, Blurring Diffusion.
- **Coarse to fine:** VAR (generation by scales), Diffusion Autoencoders (a separate semantic code and details).
- **A learned ladder of latents:** hierarchical VAEs (VDVAE, NVAE) — dozens of levels from coarse to fine. The closest relatives of step 1b, possibly a convenient starting point.
- **A learned forward diffusion process:** Neural Diffusion Models.
- **Ordinary diffusion also goes from coarse to fine:** early steps set shape and class, late steps set details. Swapping the condition mid-generation (SDEdit, Prompt-to-Prompt) already gives part of ability I2. This is the main baseline to beat.

What, as far as is known, is not taken:
- a label-free learned abstraction as the basis of imagination, tested on abilities I1-I4;
- one and the same model for imagination, surprise and sleep;
- longer term, a ladder shared by several modalities.

Before step 1, check recent work from 2025-2026.

### 4.3. Why this could be a "concise" discovery

VAEs, diffusion and GANs came from restating a problem in one sentence, "X is really Y", where Y is from another field and a simple loss function followed from the sentence. Here the sentence is "imagination is inverting abstraction".

Fallback candidates if this one does not work:
- imagination = predicting consequences without acting (world model, JEPA);
- concept = what does not change when the modality changes (agreement of several teachers, CLIP);
- understanding = compression that can be executed.

---

## 5. Around imagination

Everything below exists so that imagination has somewhere to live, something to work with, and a reason to exist.

### 5.1. A shared representation space — where imagination lives

- A shared latent space where concepts from all modalities live together.
- Learned operations on it: shift, mix, "scroll forward".
- Decoders from any state into an image, text or sound: to check itself or to answer.
- Several "silent" steps in the space before answering.
- Train on predicting the consequences of an intervention ("here is a state, here is a change, what will the state become"), not on predicting the next word.

What is known: internal spaces emerge in networks by themselves. In Othello-GPT the model was trained on move records, and inside it a board was found that can be edited. What is missing: the model cannot deliberately enter this space, stay there and turn objects around. Today embeddings are a warehouse for nearest-neighbour lookup, not a workshop.

Ready-made bricks: CLIP and ImageBind (a shared space for modalities), AM-RADIO (one model from several teachers), the Platonic Representation Hypothesis (representations of different models converge to a shared one).

### 5.2. Iterative thinking — what imagination works with

Imagination is not one pass but several steps. What an ordinary network cannot do and what fixes it:

| What it cannot do | Mechanism | What already exists | For which ability |
|---|---|---|---|
| Think longer on hard problems | recurrence, adaptive depth | ACT, Universal Transformer, recurrent depth, HRM, TRM | I3 |
| Hold separate objects and bind properties to them (binding) | slots | Slot Attention | I2, I3 |
| Check itself | transition model + contradiction score | energy-based models | I3 |

TRM (Tiny Recursive Model, 2025): about 7M parameters, iteratively refines a hidden state and the answer, about 45% on ARC-AGI-1. No encyclopedia inside, only the ability to turn a problem over.

How past breakthroughs were made (convolution, LSTM, residual, attention): a precise diagnosis of "what the architecture fundamentally cannot do" -> the minimal mechanism that fixes it.

### 5.3. Memory and sleep — why imagination is needed every day

As in humans (complementary learning systems theory): the hippocampus memorises fast but unreliably; the cortex learns slowly but durably; during sleep experience is transferred.

What is known about sleep:
1. replay: experience is replayed, sped up, in sync with cortical rhythms;
2. extracting the essence: after sleep, a hidden rule in a task is found 2-3 times more often (Wagner et al., 2004: 59% vs 23%). Details are lost, the rule stays. This is a direct link to hypothesis 1.2;
3. pruning: during the day connections strengthen, during sleep they weaken uniformly, the incidental is filtered out (synaptic homeostasis hypothesis);
4. selection: what is tagged as important for the future is consolidated better;
5. recombination: in REM sleep memory is mixed with older memory (more hypotheses here).

How imagination uses this:
- **surprise**: imagined one thing, saw another -> write it into fast memory;
- **sleep**: imagined replays of the past protect the core from forgetting; the essence is squeezed into the core, the incidental is weakened.

Strictly speaking there are not three roles but two functions: generate (imagination and replay are the same generation) and score the mismatch (surprise).

Nearby: generative replay (2017), its diffusion version DDGR (2023), brain-inspired replay (van de Ven et al., 2020). There the generator is a separate model used only for replay. Titans chooses what to memorise by surprise; Nested Learning updates parts of the model at different rates.

### 5.4. A core without an encyclopedia

A model does not need to know Chinese emperors to imagine and solve simple tasks. Facts come from outside: memory, search, a database.

Close: "cognitive core" (Karpathy, 2025), RETRO, the Phi models.

Correction: the core cannot be empty. A baby is empty of knowledge but not of structure: it has innate priors (object permanence, faces, quantity, basic physics). The core should be pretrained not on facts but on the structure of the world. The ability to imagine is itself such a prior.

### 5.5. The universal block (cortex-block)

The neocortex consists of similar columns running one algorithm, which differ in their wiring (Mountcastle's hypothesis; ferrets whose auditory cortex learned to see). Correction: this is about the cortex, not the whole brain.

The idea:
- one reusable block from which different setups are assembled;
- block size and density are the performance knob;
- blocks can be pretrained, shared, and updated (federated learning);
- each block is unique through its experience;
- many blocks in parallel, like attention heads.

Why 8 heads and not one: one head gives one mixing per position and cannot look at two things at once; several heads look into different subspaces at almost the same cost; specialisation emerges by itself; after training many heads can be removed. Conclusion: do not assign roles to blocks in advance.

The main problem: independently trained networks are internally incompatible (Git Re-Basin). The solution is a shared language, and that is the imagination space from 5.1. Blocks are unique inside but speak through it at their inputs and outputs. Tools: model stitching (stitching with one linear layer), relative representations (describing a point through its similarity to shared "anchors").

Close: Recurrent Independent Mechanisms (the closest direct predecessor), Thousand Brains (Hawkins, Numenta), Mixture of Experts, task vectors, LoraHub.

### 5.6. The "prefrontal cortex"

A router that decides:
- when the automatic mode is enough and when to switch on detailed imagination;
- how many steps to think;
- which blocks and modules to call and how to mix their answers.

Close: Global Workspace Theory, Shared Global Workspace (Goyal et al., 2021), MoE routers. What is missing: a controller that manages thinking depth and the imagination mode.

### 5.7. Plug-in modules and learning from feedback

- Input and output modules attach to the core: text, image, sound, actions. Language is one of the outputs, not the basis of thinking.
- Learning as in humans: a few examples + "good/bad" + iterations. Reward is a sparse signal; most learning comes from observation and prediction. RL changes skills, not just style.

---

## 6. How it all connects

```
input (text / image / sound / action)
  -> encoder module
  -> IMAGINATION SPACE  <->  fast memory
       ^  inverting abstraction: essence -> specifics
       ^  iterative steps: cortex-block x N
       ^  router: automatic or detailed, how many steps
  -> decoder module
  -> output (text / image / sound / action)

surprise:      imagined vs real -> what to write into memory
at night:      fast memory -> sleep (imagined replays, essence, pruning) -> slow update of blocks
between people: exchanging blocks through the imagination space as a shared language
```

The parts are known separately; the combination has not been studied. That it gives more than the sum of its parts is a hypothesis; steps 1-3 test it.

---

## 7. Priorities

| Level | What | Steps |
|---|---|---|
| Core | imagination as inverting abstraction (I1, I2) | 0, 1 |
| Right after the core | imagination for surprise and sleep | 2, 3 |
| Next | "what if" and iterative imagination (I3) | 4 |
| Later | imagination across modalities (I4) | 5 |
| Deferred | blocks, router, block exchange | 6 |

Rule: do not start the next level until the current one has a result, positive or negative.

---

## 8. What already exists

| Part | Close work | What is missing there |
|---|---|---|
| Coarse-to-fine generation | Cold Diffusion, Inverse Heat Dissipation, Blurring Diffusion, VAR, Diffusion Autoencoders | label-free abstraction as the basis of imagination |
| A learned ladder of latents | VDVAE, NVAE, Neural Diffusion Models | evaluation by imagination abilities, a link to memory |
| Editing mid-generation | SDEdit, Prompt-to-Prompt | an explicit essence separated from details |
| World model | JEPA, World Models, Dreamer, Genie | imagination through abstraction |
| Thinking in a space, not in words | Coconut, Visual Sketchpad, recurrent depth | a shared space for all modalities |
| A shared space for modalities | CLIP, ImageBind, Platonic Representation Hypothesis | operations and simulation in the space |
| Iterative core | HRM, TRM, Universal Transformer | modalities, memory |
| Memorising on the fly | Titans, Nested Learning / Hope, fast weights | surprise from imagination |
| Not forgetting | generative replay, DDGR, brain-inspired replay | one generator for imagination, surprise and replay |
| Identical blocks | RIMs, Thousand Brains, MoE | a shared language for exchange between models |
| Router | Shared Global Workspace, MoE routers | control of the imagination mode |
| Module exchange | task vectors, LoraHub, model stitching, relative representations | compatibility of unique blocks with different experience |

---

## 9. Experiment plan

### 9.1. Rules

- A one-pager before every run: hypothesis, loss function, baselines, numeric success and failure thresholds.
- Strong baselines, not "from scratch".
- Equal budget: the same number of parameters and training steps.
- Ablation: remove your idea and see what changes.
- At least 3 seeds, show the spread.
- Measure exactly what you claim.
- Start with toy data where the result is visible by eye; the second point must be harder (CIFAR-10).
- A negative result is written up as thoroughly as a positive one.

### 9.2. Step 0. 1-2 evenings: the imagination bench

- Repository, MLflow, fixed seeds, a one-pager template.
- A check of recent 2025-2026 work along section 4.2.
- Data: Morpho-MNIST (MNIST with measurable stroke thickness, slant, width and length), Fashion-MNIST, CIFAR-10.
- Judges: trained and frozen classifiers for each dataset; for style, the Morpho-MNIST measurers.
- A script that scores I1 and I2 the same way for any generative model.

### 9.3. Step 1. 2-3 weekends: imagination on images (I1, I2)

Model variants:
- **1a. Hand-crafted abstraction** (setup check): blurring -> downscaling -> loss of contrast -> class embedding, reverse process as in Cold Diffusion. Trap: deterministic destruction collapses generation to the mean; noise at every step is most likely needed.
- **1b. Learned abstraction with a label on top:** a hierarchical encoder, z_T tied to a class embedding.
- **1c. Learned abstraction without labels:** z_T is a small latent found by the model. The main candidate.

Baselines (same budget):
- conditional DDPM; for I2, with the class swapped mid-generation (in the spirit of SDEdit);
- a hierarchical VAE (VDVAE-like).

Metrics and thresholds:

| Ability | Metric | Success |
|---|---|---|
| Plausibility (precondition) | judge accuracy on generated samples | not below the best baseline minus 2 pp |
| I1: diversity from one essence | recall in judge features, mean pairwise distance within one essence | not below the best baseline |
| I2: swapping the essence keeps the style | share of images with the new class by the judge; correlation of thickness and slant before and after (Morpho-MNIST) | new class >= 90%, style correlation above both baselines by at least 0.1 |
| I2: swapping the style keeps the essence | share of images where the judge sees the original class after changing thickness or slant | >= 95% and not below the baselines |
| Essence is not the label (for 1c) | linear-probe class accuracy from z_T; generation diversity from one z_T | probe >= 90%, and different z_T of one class give noticeably different images |
| Cost | generation steps at equal quality | no more than DDPM |

Failure: neither 1b nor 1c beats the baselines on I2, and neither beats either baseline on I1. Then "imagination as inverting abstraction" gives nothing beyond existing generative models. This is recorded as a result, and the next candidate from 4.3 is chosen.

Second point: repeat the best variant on CIFAR-10 (I1 and class swap by the judge, without style measurers).

### 9.4. Step 2. 1-2 weekends: sleep through imagination

- Split-MNIST in class-incremental mode only as a setup check. The main measurement is Split-Fashion-MNIST, then Split-CIFAR-10.
- A core classifier + fast memory + a sleep phase in which the model from step 1 generates replays of the past.
- Compare:
  1. plain fine-tuning (strong forgetting expected);
  2. joint training on all data (the ceiling, an unreachable reference);
  3. a buffer of real examples of the same size in bytes as the generator (the fair bound);
  4. generative replay with ordinary diffusion of the same size (like DDGR);
  5. sleep through imagination (the model from step 1).
- Sleep ablation: replay only -> + essence extraction -> + pruning.
- Metrics: mean accuracy over all tasks at the end; forgetting (accuracy drop on the first task); I1 and I2 of the imagination model after all sleep phases (has imagination degraded).
- Success: variant 5 is no worse than variant 4 and within 3 pp of variant 3; I1-I2 drop by no more than 5% after sleep.
- Expectation: on Split-CIFAR-10 generative replay is historically weak; failure there is likely and also informative.

### 9.5. Step 3. 1-2 weekends: surprise from imagination

- Definition before the run: surprise = reconstruction error of an example at level t of the ladder (main option) and ELBO (fallback).
- Surprise decides what goes into a fixed-size fast memory.
- Compare with selection methods: random, reservoir sampling, herding (as in iCaRL), by classifier loss.
- Look by eye at what got into memory: selection by surprise favours outliers and mislabelled examples.
- Single model vs standard pipeline: (A) one model for replay and surprise; (B) a separate generator for replay + selection by classifier loss, the same total parameter budget.
- Success: surprise beats the best simple selection method by at least 2 pp at the same memory size; (A) is no worse than (B) by more than 2 pp.
- Failure: surprise is no better than reservoir, or (A) is clearly worse than (B). Then the "imagination = surprise = sleep" link is a nice analogy, not an engineering principle.

### 9.6. Decision point after steps 1-3

- The thesis is confirmed at least partially: write up the results (a short workshop paper or an open report with code) and go to steps 4-6.
- Not confirmed: write up the negative result, return to the fallback formulations from 4.3, pick the next one.

### 9.7. Step 4. 2-3 weekends: "what if" and iterative imagination (I3)

- A grid world: several objects with colour and shape, simple rules (move, recolour, rotate, collide).
- Task: given an initial state and a sequence of interventions, imagine the final state.
- Models: a TRM-like iterative core on top of the space from step 1; baselines — an ordinary transformer of the same size and TRM with a single pass (ablation of iterations).
- Understanding test: train on chains of up to 5 steps, test on 10-15.
- Metrics: exact match of the final state by chain length (a curve, not a single number); the share of errors where properties are mixed up between objects.
- Expected failure: properties mixed up between objects. Add slots and compare.
- Success: at length 10, accuracy is at least half of the accuracy at length 5; slots cut binding errors at least in half.
- Resources: one GPU for a small grid. Full ARC-AGI for TRM per its README is about 4 H100 for 3 days, that is a rental.

### 9.8. Step 5. Later: imagination across modalities (I4)

- Toy point: MNIST + Free Spoken Digit Dataset (the same digit as an image and as a sound). A shared essence, unfolding into any modality.
- Test: essence from sound -> image, essence from image -> sound; judges for both modalities; I1-I2 within each.
- Serious point: a shared space from teachers (CLIP for images and text, CLAP for sound), image retrieval by sound (recall@k vs ImageBind).
- The same step tests whether the abstraction ladder can be shared across modalities.

### 9.9. Step 6. Later: blocks, router, exchange

- N identical cortex-blocks; the router chooses whom to call and how many steps to think.
- Baselines: RIMs, ordinary MoE.
- Specialisation: mutual information between block index and task type.
- Exchanging blocks between two models through the imagination space. Three interfaces: no adaptation, linear stitching, relative representations.
- The main metric is still the same: do I1-I4 improve.

---

## 10. Risks

| Risk | How to notice early | What to do |
|---|---|---|
| Scope: many ideas for one person | a month has passed and step 1 is not closed | stick to the priority table in section 7 |
| The essence degenerates into the class label | z_T of one class give almost identical images | variant 1c without labels, capacity limits, linear probes |
| The learned ladder degenerates into ordinary compression | levels z_t do not differ in meaning, a swap in the middle does not work | explicit per-level capacity limits, probes at every level |
| Ordinary diffusion already does the same | the baseline with a swapped condition is no worse on I2 | admit it, shift the focus to sleep and surprise or to the fallback formulations |
| Toy data proves nothing | everything works on MNIST and breaks on CIFAR | CIFAR-10 as the mandatory second point |
| The idea was already done in 2025-2026 | the search in step 0 | shift the focus to what is missing: the single model and the imagination bench |
| Sleep corrupts imagination: generator errors accumulate from task to task | I1-I2 drop with every sleep phase | measure in step 2, mix in a few real examples |

---

## 11. Background

The project grew out of a 2023 master's thesis ("Accelerating training with an imaginary pretrained neural network", KazNU). The original idea was broader: a universal core that understands the world in compressed form, learns from large models and is controlled by a "prefrontal cortex".

It did not work out then for three reasons: the merging layer was a stateless FC layer without iterations; the training objective was CIFAR-10 classification; the comparison was against training from scratch, without timing, ablations or seeds. The rules in section 9.1 follow directly from this.

---

## 12. Reading list

Imagination and coarse-to-fine generation:
- DDPM, Ho et al., 2020 - https://arxiv.org/abs/2006.11239
- Cold Diffusion, Bansal et al., 2022 - https://arxiv.org/abs/2208.09392
- Generative Modelling with Inverse Heat Dissipation, Rissanen et al., 2022 - https://arxiv.org/abs/2206.13397
- Blurring Diffusion Models, Hoogeboom & Salimans, 2022 - https://arxiv.org/abs/2209.05557
- Visual Autoregressive Modeling (VAR), 2024 - https://arxiv.org/abs/2404.02905
- Diffusion Autoencoders, Preechakul et al., 2021 - https://arxiv.org/abs/2111.15640
- Very Deep VAEs (VDVAE), Child, 2020 - https://arxiv.org/abs/2011.10650
- NVAE, Vahdat & Kautz, 2020 - https://arxiv.org/abs/2007.03898
- Neural Diffusion Models, Bartosh, Vetrov, Naesseth, 2023
- SDEdit, Meng et al., 2021 - https://arxiv.org/abs/2108.01073
- Prompt-to-Prompt, Hertz et al., 2022 - https://arxiv.org/abs/2208.01626
- Morpho-MNIST, Castro et al., 2018 - https://arxiv.org/abs/1809.10780

World models and representation spaces:
- World Models, Ha & Schmidhuber, 2018 - https://arxiv.org/abs/1803.10122
- DreamerV3, Hafner et al., 2023 - https://arxiv.org/abs/2301.04104
- I-JEPA, Assran et al., 2023 - https://arxiv.org/abs/2301.08243
- Othello-GPT, Li et al., 2022 - https://arxiv.org/abs/2210.13382
- CLIP, 2021 - https://arxiv.org/abs/2103.00020
- ImageBind, 2023 - https://arxiv.org/abs/2305.05665
- AM-RADIO, 2023 - https://arxiv.org/abs/2312.06709
- The Platonic Representation Hypothesis, 2024 - https://arxiv.org/abs/2405.07987
- Pretrained Transformers as Universal Computation Engines, Lu et al., 2021 - https://arxiv.org/abs/2103.05247

Iterative thinking and objects:
- Less is More: Recursive Reasoning with Tiny Networks (TRM), 2025 - https://arxiv.org/abs/2510.04871
- Adaptive Computation Time, Graves, 2016 - https://arxiv.org/abs/1603.08983
- Universal Transformers, 2018 - https://arxiv.org/abs/1807.03819
- Slot Attention, Locatello et al., 2020 - https://arxiv.org/abs/2006.15055
- Coconut (reasoning in a latent space), 2024 - https://arxiv.org/abs/2412.06769

Memory, forgetting, sleep:
- Titans, 2024 - https://arxiv.org/abs/2501.00663
- Nested Learning (Google, 2025) - https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning/
- Continual Learning with Deep Generative Replay, 2017 - https://arxiv.org/abs/1705.08690
- DDGR: Continual Learning with Deep Diffusion-based Generative Replay, Gao & Liu, ICML 2023
- Brain-inspired replay for continual learning with artificial neural networks, van de Ven et al., Nature Communications, 2020
- iCaRL (herding for memory selection), Rebuffi et al., 2016 - https://arxiv.org/abs/1611.07725
- Prioritized Experience Replay, 2015 - https://arxiv.org/abs/1511.05952
- Sleep Inspires Insight, Wagner et al., Nature, 2004

Blocks, heads, router, exchange:
- Recurrent Independent Mechanisms, Goyal et al., 2019 - https://arxiv.org/abs/1909.10893
- Coordination Among Neural Modules Through a Shared Global Workspace, Goyal et al., 2021 - https://arxiv.org/abs/2103.01197
- Analyzing Multi-Head Self-Attention (Voita et al.), 2019 - https://arxiv.org/abs/1905.09418
- Are Sixteen Heads Really Better than One? 2019 - https://arxiv.org/abs/1905.10650
- Git Re-Basin, 2022 - https://arxiv.org/abs/2209.04836
- Relative Representations Enable Zero-Shot Latent Space Communication, Moschella et al., 2022 - https://arxiv.org/abs/2209.15430
- Revisiting Model Stitching to Compare Neural Representations, Bansal et al., 2021 - https://arxiv.org/abs/2106.07682
- Editing Models with Task Arithmetic, 2022 - https://arxiv.org/abs/2212.04089
- LoraHub, 2023 - https://arxiv.org/abs/2307.13269
- Thousand Brains Project (Numenta) and Jeff Hawkins's book "A Thousand Brains"

Data:
- Free Spoken Digit Dataset (spoken digits, for step 5)
