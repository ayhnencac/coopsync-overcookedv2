# Focused literature review and positioning

> **Historical scope:** this review documents the earlier graph-representation proposal. The current RGB pointer-chain project has a focused [related-work review](PARTNER_LOOP_RELATED_WORK.md). The graph-specific recommendation below is not the current project plan.

Reviewed 2026-12-03. This is a focused course-project review, not an exhaustive
systematic review or proof of first-of-its-kind novelty. Eight primary papers were
downloaded and their method/evaluation sections inspected. Source URLs are in
`papers/sources.json`; page locators below refer to PDF pages (not printed pagination).
The downloaded papers are reference material, not redistributed project data.

## Search and selection

Search families: multimodal multi-agent communication; visual/sketch communication;
sender-receiver collaborative drawing; text versus visual graph representation;
graph encoding and communication cost. Sources: arXiv, ACL Anthology, NeurIPS,
CVF, author repositories. The search moved from communication games to graph
encoding because the proposed pilot uses spatial graphs. This second search found
GITA, a particularly important overlap omitted by the initial brainstorming.

Include papers with explicit sender/receiver roles, a manipulable communication
channel, or controlled graph representations. Exclude generic multi-agent role
orchestration and multimodal retrieval papers without a relevant comparison.
The eight below cover foundational games and directly relevant representation
controls; recent search hits not read in full are not used as novelty evidence.

## Evidence matrix

| Paper | Input/channel; method | Evaluation inspected | Consequence for this project |
|---|---|---|---|
| CoDraw (ACL 2019) | Teller sees clip-art scene; Drawer reconstructs via language. Neural scene-to-sequence Teller and Drawer; auxiliary supervision and Teller RL. | Scene similarity, human-machine and machine-machine experiments, crosstalk split. | Sender/receiver scene transfer is established. Separate geometric fidelity from task success. |
| Learning to Draw (NeurIPS 2021) | Sender draws continuous line primitives; receiver matches a photo. Frozen VGG backbone plus trained modules and differentiable renderer. | Instance and class-based reference games, perceptual-loss ablations. | Visual messages and deterministic renderers are established; success does not imply human interpretability. |
| Emergent Graphical Conventions (arXiv v4, 2023) | Sequential sketches; receiver can wait or identify target class. Joint policy learning with decayed reward. | Sender-fixed, max-step, one-step, reward-surrogate controls; unseen images/classes. | Efficiency and abstraction require explicit measurements, not just short-looking sketches. |
| Iconary (EMNLP 2021) | Drawer arranges icons; Guesser predicts phrase. T5 models use symbolic icon descriptions and drawing tokens. | Fixed guess/drawing budgets; in-/out-of-domain human-AI and automated metrics. | A visually presented game can still be solved through text serialization; representation is a major confound. |
| COMMA (TMLR 2025) | Solver sees puzzle; Expert sees manual; language communication and environment actions. | Ten puzzle types, partial/full success, tokens, mistakes, conversational limits. | Partial observability and communication cost are established. Our task is smaller and diagnostic. |
| Sketchtopia (CVPR 2025) | Asynchronous sketches, text guesses and iconic feedback; learned action controller, diffusion drawer, retrieval guesser. | Human-agent play, success, feedback responsiveness and timing. | Do not claim single-round work measures asynchronous cooperation or human usability. |
| Talk like a Graph (ICLR 2024; inspected arXiv v1) | Multiple text encodings of the same graph to pretrained LLMs. | Six basic graph tasks, prompt encodings, graph generators and model capacities. | Text representation already changes reasoning. Add controlled prose/JSON comparisons. |
| GITA (NeurIPS 2024) | Graph visualizer, textual describer, questioner and VLM reasoner; zero-shot and LoRA settings. | GVLQA, text/vision-only/combined comparisons and rendering augmentations. | Text-vs-image graph reasoning is already covered. Our contribution cannot simply repeat this claim. |

## Method and experiment notes

### 1. CoDraw

[Paper](https://aclanthology.org/P19-1651/), PDF pp. 3–8, §§3–6, Table 1.
The task uses clip-art identities plus position, scale and orientation. Its metric
combines object overlap with unary and pairwise agreement. The studied neural
models simplify human gameplay by using a silent Drawer. The Teller is refined
with auxiliary scene prediction and REINFORCE while fixing the Drawer. A warning
from the experiments is that co-adapted pairs can communicate through an accidental
codebook. The crosstalk protocol pairs agents trained on disjoint dataset halves.
Our frozen-model design avoids project-specific joint training, but cannot claim
general interoperability from two contexts of the same base model.

### 2. Learning to Draw

[Paper](https://arxiv.org/abs/2106.02067), PDF pp. 3–7, §§3–4.3, Table 1.
The sender generates line endpoints using an MLP; a differentiable rasterizer
turns them into pixels. The receiver compares sketch and candidate-image features.
Training uses a margin objective, optionally adding perceptual feature losses.
The original game and object-oriented variants differ in distractor selection and
whether the target is the same photograph. Adding perceptual supervision improves
interpretability without guaranteeing a communication-accuracy improvement.
Thus our renderer should be described as a controlled encoder, not a newly learned
visual language; message readability and downstream correctness are different.

### 3. Emergent Graphical Conventions

[Paper](https://arxiv.org/abs/2111.14210v4), PDF pp. 4–8, §§3–5.2.
The sender adds five strokes per step; the receiver chooses a target or waits.
Rewards decay with interaction length. Pretrained sketching/vision components
support joint policy optimization. Controls disable early decisions, sender
adaptation or sequential play. The paper reports 30,000 training iterations and
approximately 20 hours per experiment on an RTX A6000 (p. 7), far beyond our
one-GPU-hour ceiling. Its experiments address evolved conventions and generalization;
we instead freeze model weights and study externally defined encodings.

### 4. Iconary

[Paper](https://aclanthology.org/2021.emnlp-main.141/), PDF pp. 5–8, §§3–5,
Tables 4–6. TGuesser serializes icons as text names with size/rotation modifiers;
TDrawer generates icon and quantized geometry tokens. Their evaluation limits
the number of guesses/drawings because time alone favors faster AI players.
The authors avoid AI-AI evaluation as their models can win with human-unreadable
drawings. Ablations test pretrained-model size, lexical generalization tricks
and icon-description details. The study motivates explicit action budgets and
the distinction between visual presentation and the representation consumed by a model.

### 5. COMMA

[Paper](https://arxiv.org/abs/2410.07553v3), PDF pp. 3–7, §§3–5.1, Table 1.
An Expert knows a manual; a Solver sees the current puzzle and environmental
feedback. Messages and actions are tracked in separate agent contexts. Experiments
limit conversation to ten turns and mistakes to three, using fixed puzzle
initializations. Primary metrics include full and partial success, mistakes,
turns and token usage. A token-based conciseness term is combined with partial
success. Table 1 shows substantial differences across models and puzzles, not a
universal inability to cooperate. Our pilot must preserve role isolation and
report costs, while avoiding claims about all current frontier models.

### 6. Sketchtopia

[Paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Khan_Sketchtopia_A_Dataset_and_Foundational_Agents_for_Benchmarking_Asynchronous_Multimodal_CVPR_2025_paper.pdf),
PDF pp. 4, 6–8, §§4–6, Table 5. An ActionDecider selects when to draw, guess,
give feedback or wait. DrawBot uses diffusion with conditioning adapters and
LoRA; GuessBot retrieves historical sessions using visual embeddings and timing.
The evaluation includes 800 human-human/human-agent sessions, success, feedback
responsiveness and asynchronous timing metrics. The proposed project's static,
single-message setting intentionally excludes these dynamics. We cannot use a
single-round result to claim improved interactive user experience.

### 7. Talk like a Graph

[Paper](https://arxiv.org/abs/2310.04560), PDF pp. 3–5, §§2.2–3.2, Table 1;
[author repository](https://github.com/google-research/talk-like-a-graph) confirms
ICLR 2024 citation metadata. It tests adjacency, incident and narrative encodings
with several prompting methods. Basic tasks include edge existence, degree,
counts, connected nodes and cycle detection. Results vary materially by encoding
and task, and majority-label baselines can be strong. We therefore use balanced labels and paired scene-level comparisons; question-only
model controls were implemented as a separate post-pilot diagnostic. A
free-form description and JSON may contain different facts; comparing those alone
cannot identify a pure modality effect.

### 8. GITA — closest representation overlap

[Paper](https://arxiv.org/abs/2402.02130), inspected v5, PDF pp. 3–7,
§§3–5.1, Table 1. A visualizer and templated describer encode the same graph;
a questioner adds task instructions. GVLQA derives visual/text samples from
existing graph tasks, with layout, shape, outline and edge-thickness variations.
Experiments compare textual models, visual-only VLMs and visual-plus-text VLMs
in zero-shot and fine-tuned settings. Visual-only performance is not universally
better than text. This substantially overlaps a generic "images help graph
reasoning" proposal. Our defensible change is to insert an imperfect visual
sender, reuse its extracted structure across formats, and measure upstream
errors separately from receiver interpretation. This is a scoped course extension,
not a proven novel research gap.

## Revised research scope

**Recommendation: adjust and continue conditionally.** Study representation-sensitive
error propagation in frozen VLM sender/receiver systems. A's observation is the
original image; B's private questions are unavailable to A. A produces one
reusable representation. The three matched channels (JSON, deterministic prose,
diagram) encode the same predicted graph. Free-form prose is an end-to-end
baseline with potentially different content. Direct-image access is a reference,
not a guaranteed upper bound. Oracle structure is diagnostic only.

The primary estimate is the paired accuracy difference between matched JSON and
diagram on the same scenes. Auxiliary analysis measures extraction fidelity and
receiver errors given the extracted graph. Add task-relevant omissions or a
single feedback turn only after the initial task demonstrates useful headroom.

Claims we can support after experiments: conditional differences for a named
model, fixed renderer and synthetic task distribution; measured inference costs;
specific error cases. Claims we cannot support: a universal best channel, general
multi-agent superiority, a novel communication-learning algorithm, real-user
benefits, or superiority to the latest strongest models.

## Scope threats and mitigation

- Graph labels simplify correspondence; results will not establish natural-image competence.
- Grid adjacency constrains the distribution. General graph reasoning is outside scope.
- Fixed coordinates help JSON; axes help images. Disclose both and retain identical semantics.
- Generated prose is deterministic serialization, not a separately trained sender.
- No-image/question-only controls test label and query-pattern priors.
- Schema-invalid extraction is an operational failure, not repaired using evaluator truth.
- Treat paired scenes as independent units; 288 correlated questions are not 288 trials.
- Use new seeds after selecting settings; pilot tuning cannot count as held-out evaluation.
- Track sender and receiver cost separately and distinguish cached research cost from per-task deployment cost.

## Remaining literature uncertainty

Eight papers are enough to ground a course proposal, not to rule out closer 2026
work. Additional search hits on heterogeneous emergent communication and KV-cache
transfer concern different channels/training assumptions and were screened but not
used as evidence. Before claiming publication-level novelty, perform forward and
backward citation searches on GITA, COMMA and graph representation evaluations.
