# Partner-conditioned visual reprocessing for multimodal multi-agent communication

**Embodied benchmark revision:** The concise course proposal and three-scenario experiment table are in [adaloop_embodied_proposal.md](adaloop_embodied_proposal.md). This longer file retains the exploratory synthetic and benchmark diagnostics; its COMBO yes/no trials are not evidence for AdaLoop or non-text communication.

**Interactive AI course project proposal (working draft)**  
**Team members:** ____________________

## Motivation and research question

In TeamCraft, can one Minecraft agent improve a teammate’s next action by sending a bounded RGB crop, and can a request-conditioned visual loop choose what to inspect at a fixed byte budget? We compare RGB crops, short text, and symbolic messages on paired builds. The synthetic pointer task diagnoses the visual loop. COMBO TDW-Game/Cook provide a secondary embodied control. TeamCraft evaluation remains to be run.

We study a cooperative game where one agent sees a private RGB scene and the other sends a visual glyph and short text instruction, receives one RGB crop, and chooses its next request from that reply. We ask: **can a question-conditioned visual loop learn to follow a partner-specified chain of visual evidence, and do supervised intermediate visual locations make the joint decision more reliable?** A simpler RGB relay measures when partner conditioning must occur before spatial pooling. A variable one/two-hop pointer chain tests repeated visual search, the need for both text and pixels, and whether the instruction can reduce computation through early stopping.

[AdaLoop](https://arxiv.org/pdf/2610.21323) uses a question to condition repeated transformations inside a frozen pretrained VLM vision encoder, supervises each loop depth, and can stop when consecutive answers agree. We study an interaction extension: the question is an RGB message from another agent, and the outcome is that agent's downstream decision. Our trained encoders are small and trained from scratch. The RGB relay compares visual query matching before and after spatial pooling. The harder pointer chain uses a weight-tied query-state attention loop and supervises the glyph, first pointer, and second pointer locations during training. We measure final team accuracy and the number of visual passes actually executed. **AdaLoop trains from final-answer annotations at each depth and does not require visual-location labels; our positive pointer-chain result uses simulator-provided location supervision.** This makes our experiment an extension of the visual-loop idea under a different supervision regime, rather than a direct replication.

[CoDraw](https://aclanthology.org/P19-1651/) and [Iconary](https://aclanthology.org/2021.emnlp-main.141/) study grounded communication with drawing and text; [COMMA](https://arxiv.org/abs/2410.07553) studies asymmetric multimodal agents communicating through language. Our controlled questions concern how partner feedback guides sequential visual search and which RGB information must survive the bounded reply. A focused [related-work comparison](../research/PARTNER_LOOP_RELATED_WORK.md) distinguishes these claims from prior multimodal games and visual-reasoning methods.

## Revised environment choice

The main closed-loop evaluation should use **TeamCraft**. It supplies multiple Minecraft agents, rendered RGB views, inventories, actions, multimodal goals, and a shared world. Its Python API returns all agents’ views to the central caller; our adapter must pass only each agent’s own assigned view into that agent’s policy. The released build configurations contain 250 scenes with two to four agents and five to twelve target blocks. We will use the largest two-agent builds and three-agent builds for the main comparison, with five-block scenes reserved for runtime checks. We added a bounded image-crop communication channel between teammates and will compare it with chat under a measured byte budget. The synthetic RGB pointer game remains a mechanism diagnostic and a training sanity check. **TeamCraft has passed two environment and image-channel checks plus a two-block action probe, but no policy comparison has been run.** The action probe used answer-key coordinates and is excluded from method performance. Java, Node, Python and a user-space display server run from persistent storage. Its observations also include local voxel state and inventory, which we restrict or match across conditions when attributing value to RGB communication.

| Environment | Interactive team task | Visual information and communication | Current project status |
|---|---|---|---|
| [TeamCraft](https://github.com/teamcraft-bench/teamcraft) | Multiple Minecraft agents build to multimodal specifications | Private RGB camera and agent actions; published interface includes chat; image-crop relay added in our adapter | Two build seeds completed reset and private RGB relay; one answer-key action probe placed two blocks; no policy comparison |
| [COMBO TDW-Game/Cook](https://github.com/UMass-Embodied-AGI/COMBO) | Agents pass puzzle pieces or ingredients and react to teammates | First-person RGB; our current pilots send one-bit visual-derived votes | Native pilot running; use as secondary closed-loop control |
| [PARTNR](https://github.com/facebookresearch/partnr-planner) | Human and robot coordinate household manipulation | Embodied views, language tasks, longer plans | RGB replay tested; official full-task runner incomplete |
| [COMRAD](https://github.com/TTomilin/COMRAD) | First-person cooperative Doom scenarios with asymmetric roles and timing | Fast private RGB observations; an explicit communication channel would be our addition | Candidate for high-throughput stress test; unrun |

The TeamCraft experiment must verify that its assigned private views actually create information the teammate lacks. In the released BuildEnv configuration, three target observation viewpoints are captured before building and the central API receives them all. We must allocate views asymmetrically and hide the target voxel state from the policies while preserving it in the environment for scoring. We will select tasks where a target pattern, object state, or build error is visible to one agent and affects another agent's next placement. The comparison will use paired scenes and agents with identical actions and compute budgets, varying only the transmitted message. Metrics include task success, build errors, steps, encoded bytes, and image reads.

This is a difficult benchmark even with the official access pattern. The published TeamCraft-VLA-7B building test reports 42% task success for its centralized model and 0% for its decentralized model trained on the full dataset; their subgoal rates are 81% and 38%, respectively ([paper, Table 6](https://xfgao.github.io/paper/Arxiv2024_TeamCraft.pdf#page=15)). Our split-target-view protocol changes the observation setting, so those figures are context rather than direct baselines. We will report block-level progress alongside full completion to avoid a floor effect.

### Proposed TeamCraft learning module

Each agent keeps a spatial memory of its own RGB camera and assigned target snapshots. A teammate can send an RGB view of its unfinished build as a request. The sender makes one visual pass over its private target views, scores image regions for relevance to that request, and either sends a JPEG crop or takes another request-conditioned pass. A small stop head predicts whether the next pass is worth its image-read cost. The receiver uses the returned pixels and its own camera to choose a build action. This makes both the request and reply visual, while the Minecraft actions remain interactive and change subsequent observations.

For the course-scale training run, freeze the base vision-language policy and train only a spatial crop selector and stop head on paired build scenes. Supervisory targets come from the reduction in the receiver's next-action loss when a candidate private crop is revealed; full-scene target voxels are used only to construct training labels and score completed builds. Compare no message, short text, a symbolic block label, a fixed JPEG view, a one-pass learned crop, and an adaptive one-to-three-pass crop at matched encoded-byte budgets. Hold out build shapes and material combinations. If the frozen action policy stays at zero block progress, first evaluate next-block decisions with the same RGB observations and only claim full-task gains after an actual rollout succeeds.

## Communication channel and comparison

Our primary experiment sends an RGB glyph request from B to A and a bounded RGB crop from A to B. A separate pointer-chain variant also sends one direction word and a hop-count word. The trained sender processes the visual request and private RGB tokens; the receiver uses the returned crop to select its next visual request. TDW pilots use one-bit yes/no messages generated from RGB by a frozen Qwen2.5-VL model, while the action planner also sees structured object state. Those pilots test whether a visual-derived signal changes action and do not test image transmission or AdaLoop encoder training.

| Experiment | What crosses between agents | Current evidence |
|---|---|---|
| Synthetic RGB relay and pointer chain | RGB glyph request and RGB crop reply; the pointer chain also includes direction and hop-count words | Trained small visual sender and evaluated joint decisions |
| TDW-Game and TDW-Cook pilots | One-bit yes/no decisions derived from private RGB by a frozen VLM | Action and communication pilots only; equivalent to a fixed two-word vocabulary |
| Planned embodied visual exchange | Encoded RGB crop request and crop reply | No completed closed-loop task result yet |

For the final comparison, use the same private scene, receiver decision, action planner and encoded-byte budget across three message types: a short text description, a discrete symbolic label, and an RGB crop. Within the RGB condition, compare one visual pass, fixed repeated passes, and a partner-request-conditioned stopping policy. Count both directions, including visual requests and crop bytes. Report task success, steps, transmitted bytes, and visual passes. A shared budget determines whether the crop carries information that the text and label baselines omit. This natural-scene comparison remains planned; the current measured RGB exchange is synthetic.

## Environment and interaction

Our synthetic diagnostic task is a cooperative, **coordinate-free RGB referential game with a payload-essential reply**. Sender A sees four private 16×16 RGB tiles, each containing sixteen 4×4 glyph patches. Receiver B sees four independently rendered candidate scenes and a small RGB glyph image, but does not know which candidate matches A's view. B sends only the glyph image: no location or text instruction. A searches all four tiles and sends one full RGB tile under a one-tile communication budget. B estimates where that glyph appears from its own candidate images and the clue, then reads an adjacent visual attribute from A's transmitted crop. B does not receive A's selected tile index.

The game has two turns. The first RGB clue and reply distinguish two candidate groups. B chooses its second clue from the inferred group, and A's second RGB reply resolves the pair. We generate all four candidate latent scenes **before** uniformly selecting the target. Every candidate places each query glyph in the **same tile and location**, so the sender's tile choice does not reveal the target. Candidate identity is encoded by the adjacent visual attribute in the returned pixels. Candidate-only observations carry no target information (25% population chance). Candidate scenes are rendered independently with exposure and pixel noise; copied-pixel matching is unavailable. Glyph patterns, glyph positions, tile colors, and backgrounds vary by episode. Train and test scenes use disjoint random seeds.

The stateful environment exposes separate observations and actions for A and B. Neither agent observation contains the generator's hidden glyph position or target label. B's visual clue changes which evidence A must extract; the first reply changes B's next question. Across three seeds × 1,024 scenes, an oracle sender reached **99.94% / 99.90% / 97.36%** joint accuracy at noise 0.05/0.08/0.12; masking the returned visual attribute reduced accuracy to **25.59%**, near 25% chance. The environment is small enough for controlled training and ablation. It does not yet test natural images, free-form language, navigation, or open-ended planning.

An RGB-only extension increases the game to **eight candidates and three adaptive turns**. Its seven possible glyph requests form a binary tree; all candidates still place each glyph in the same tile, and only returned attribute pixels identify the target. Three training × three test seeds gave **99.60% / 99.10%** for the early matcher at noise 0.05/0.08, versus **50.20% / 48.89%** for the matched pooled late control. Blanking returned attributes gave **13.51%**, close to 12.5% chance. A stateful three-turn API passed online/offline replay. Other companion tasks retain a symbolic mark index to isolate visual feedback placement or expand to 256 marks per tile to stress localization. All corrected variants preserve target-independent candidate generation.

A harder **text-plus-RGB two-hop** variant gives B a visual glyph and the word `LEFT` or `RIGHT`. A finds the glyph, reads a neighboring visual pointer in the specified direction, and returns the pointed-to RGB tile; B again needs an attribute pixel in that crop. A corrected generator puts **equally valid pointers on both sides**, pointing to different tiles, so the word determines which one matters. Its visual oracle reaches 100% / 99.97% at noise 0.05/0.08; following the **opposite** direction gives 24.19% / 24.22%. A learned structured sender reached **99.86% / 99.72%** over three training × three test seeds; a same-architecture no-word model reached only **55.23% / 54.96%**. Reversing the word at test time gave **25.90% / 25.93%**, and blanking the returned RGB pixels gave **25.23% / 25.26%**. A matched 41,749-parameter recurrent sender achieved **99.61%/99.63%/99.62%** at depths 1/2/3 at noise 0.08. Staged glyph-then-pointer supervision produced 99.13%/99.05% first-glyph/second-pointer attention accuracy but **99.28%** final depth-3 accuracy, so repeated passes have not improved the corrected task. Under stronger noise 0.12/0.16/0.20, the structured sender scored 96.89%/86.92%/72.95%, near receiver oracle ceilings 97.43%/88.41%/76.14%. The earlier development generator placed a recognizable pointer only on the named side; its figures are excluded from the corrected-task evidence.

A coordinate-assisted glyph variant supplies both the RGB image and its location. It serves as a reference for visual comparison when localization is given, and it tests generalization to seven held-out glyph patterns.

A further **variable-length visual pointer-chain** task adds a one/two-hop instruction to the RGB glyph and LEFT/RIGHT word. The second pointer is stored inside the first pointed-to RGB tile, and B still receives only A's returned crop. The stateful environment passes online/offline oracle replay. A learned shared-query attention loop with no explicit cross-tile lookup reached **63.81%** with final-answer loss only, versus **99.22%** when supervised at intermediate glyph/pointer/second-pointer attention locations (three paired training × three test seeds, noise 0.08, 4,000 updates). Supervising intermediate answer logits alone gave **63.69%**. This is our clearest current test of AdaLoop-style visual CoT in an interactive multi-agent task. Across eight paired training seeds in two cohorts, visual attention supervision improved joint accuracy by **+36.95 percentage points** (exploratory 95% t interval **+35.13 to +38.76**). A 20,000-update no-auxiliary loop remained at 64.38%; a larger 147,716-parameter three-layer full spatial-token Transformer trained on the final answer for 20,000 updates reached 63.67%; shuffled attention-location targets gave 64.43%. On fresh scenes with an unseen RGB palette, the supervised model retained 99.23%. When second pointers were forced to a different tile, its accuracy was 99.34%, but flipping the hop-count word reduced it to 24.58%. Fixing B's second request to either branch gave 73.67%/74.34%, versus 99.22% with an adaptive request. An explicit text-conditioned stop policy averaged 2.505 visual passes with 99.10% joint accuracy, compared with fixed three-pass 99.22% and fixed two-pass 64.94%; an offline answer-stability rule reached only 89.41% at 2.746 nominal passes, so learning a reliable stop decision remains future work.

## Models and training

The primary matched pair has **18,753 trainable parameters** and the same learned source-patch encoder, RGB-clue encoder, and match network. The **query-after-pooling** control averages all sixteen spatial patch features in each tile before comparing with the clue. The **query-before-pooling** model compares the clue with each spatial patch feature, then aggregates those match scores. Both are trained with supervised tile labels from generated episodes using the same seeds, examples, optimizer, and update count. This isolates the timing of visual query use relative to spatial compression. The patch encoder is query-independent in both models; this pair tests spatial retention, not internal encoder recurrence.

Companion experiments train a narrow CNN with partner conditioning inside versus after visual features and a stronger spatial-attention readout. On the primary RGB-only task, a matched-parameter recurrent pair repeats the same visual body three times: the `early` variant receives the RGB clue in every body pass and the `late` variant receives it only at the token-preserving readout. The same tile target is supervised at each depth, and we evaluate depth 1/2/3 plus answer-stability stopping. Both variants reached about 99% on this task; repeating the body did not reliably help. A separate corrected symbolic deep-supervision control gained only 0.26/0.35 points from depth 1 to 2 at noise 0.1/0.2, with no further gain at depth 3.

For the pointer chain, an **88,836-parameter shared-query loop** embeds 64 RGB spatial tokens and the partner's glyph and text. At each of three passes, the query attends to the visual tokens and a shared GRU updates its state. It has no explicit cross-tile pointer lookup. The visual intermediate loss supervises attention at the glyph, direction-selected first pointer, and second pointer locations; these simulator labels are used only during training. Matched controls use final-answer loss only, intermediate answer supervision only, shuffled visual locations, or five times longer training. A label-quality sweep retained 98.62% with 90% of location targets selected for same-batch replacement but fell to 64.88% at 95% selection, under the same 4,000-update budget. A specified stop policy runs two passes for ONE HOP and three for TWO HOPS.

B currently uses a fixed visual matcher. It infers the clue's position from its candidate RGB scenes, then updates candidate scores from only A's transmitted crop. Freezing B isolates A's use of partner feedback; a learned B is a future extension. We train with AdamW on generated episodes, then evaluate held-out seeds without test-time optimization. Jobs use at most one allocated H100 concurrently, with bounded wall times and persistent Ceph storage for checkpoints, results, and caches.

## Evaluation and controls

Primary measure: four-candidate joint accuracy after two turns. Secondary measures: first-turn group accuracy, sender tile accuracy at each turn, B's inferred glyph-position accuracy, and receiver oracle ceiling. Controls include candidate-only and oracle sender decisions, shuffled RGB clues, fixed second requests, new scene seeds, unseen glyph families, unseen tile colors, stronger rendering noise, and matched architecture/training comparisons. We will report individual training-seed scores and aggregate across held-out scenes. We will not claim that token-preserving query matching demonstrates AdaLoop-style internal encoder recurrence.

## Developmental evidence and decision gate

In the **payload-essential RGB task**, three training seeds × three held-out test seeds after 4,000 updates gave **99.67% versus 63.28%** joint accuracy for query-before-pooling versus the matched query-after-pooling control at noise 0.05. At noise 0.08, these were **99.38% versus 61.86%**. Both models have 18,753 parameters. Across the three training seeds, the paired early-minus-late difference at noise 0.08 was **+37.52 percentage points** (exploratory 95% t interval **+35.54 to +39.51**). The oracle sender reached 99.90% at noise 0.08, while masking the returned visual attribute gave 25.39%, close to 25% chance.

On three additional fresh scene seeds, the early sender reached **99.39%** with adaptive requests at noise 0.08. Fixing the second request gave **75.25% or 73.27%**, shuffling the RGB clue given to A gave **39.95%**, and blanking reply pixels gave **24.54%**. These controls show that the visual request, adaptive interaction, and visual reply content all matter. An earlier coordinate-free sender-search version reached similar early-versus-late scores but exposed A's tile index to B; we treat that version as a diagnostic rather than main communication evidence.

A stronger spatial-token baseline with a shared three-pass visual body reached **99.26%** at depth 1 when the clue entered only at the readout, versus **99.41%** when it entered every body pass (noise 0.08; three training × three test seeds). Depth 3 gave **99.20% / 99.30%**. The paired early-minus-late depth-1 interval spans **−0.26 to +0.57 percentage points**. This largely closes the pooled-baseline gap and shows no reliable benefit from recurrence or answer-stability stopping on this task.

We also retrained the early sender using only even-parity 4×4 request glyphs and evaluated it on odd-parity glyphs excluded from training requests. Across three training × three test seeds, seen versus held-out joint accuracy was **99.75% versus 99.74%** at noise 0.05 and **99.50% versus 99.48%** at noise 0.08; blanking the RGB reply gave **24.35%**. This supports visual comparison rather than request-identity memorization within the same synthetic rendering family.

A first RGB-copy task saturated and was discarded. An early adaptive generator had candidate-only target leakage; its results are excluded. In the corrected symbolic 64-mark task, a compact model conditioned inside its visual feature map scored **97.4%** versus **66.6%** when the same feedback entered after narrow pooling. A stronger spatial-attention late model reached **94.4%** after 12,000 updates, close to its early counterpart at **95.4%** with uncertain seed variation. This limits the claim to a compression-dependent effect. In an eight-candidate, three-turn transfer test, the compact visual-feedback model reached **96.6%** versus **56.9%** for the pooled-head model. Exact-distribution training reached **95.01% versus 56.78%** at noise 0.1; fixed later requests reduced the early model to **50.43%**. A stronger spatial-token late model reached **84.53%**, and its gap to the **93.39%** early counterpart varied substantially across training seeds.

In the coordinate-assisted RGB glyph variant, a generic FiLM sender failed to learn visual comparison. A learned local matcher reached **99.0%** at moderate noise and **99.1%** on seven unseen glyph patterns. Its explicit coordinate-to-patch lookup is a reference for retained spatial features, not learned open-ended localization. A 256-mark symbolic search stress test similarly showed that an explicit query-location image mask solved a task where learned token embeddings failed after 3,000 updates; that mask hard-codes the spatial mapping.

The course-project contribution is a target-leakage-free interactive RGB benchmark with a harder text-guided pointer chain, plus controlled tests of spatial retention, visual intermediate supervision, and instruction-dependent loop depth. On the simple RGB relay, repeated vision does **not** show a reliable depth gain once spatial tokens are preserved; on the pointer chain, a supervised third pass is necessary for two-hop requests. An integer-parity glyph split dropped accuracy from 97.47% to 89.63%, but it also flips the least-significant patch systematically. A balanced popcount-parity split with disjoint IDs and matched single-patch marginals gave 99.25% on seen-family scenes and 99.28% on unseen-family scenes; the model generalizes across novel synthetic glyphs under matched low-level statistics. Natural images, free-form language, and open-ended planning remain outside the current evidence. Visual intermediate labels come from simulator state during training; natural-scene adaptation would require another way to obtain them.

## Deliverables

A reproducible environment and training code; fixed train/test seeds and Slurm recipes; checkpoints and raw metrics on persistent storage; ablation tables and failure analysis; a short demonstration of two-turn RGB communication; final report with limitations and resource accounting. Team member names and roles can be filled in after group formation.

## Cross-benchmark evaluation

At each communication budget, compare a single visual pass, a fixed number of recurrent passes, and adaptive stopping on the same held-out episodes. Charge both directions of communication, including requests. Report transmitted bits, interaction rounds, and visual passes alongside the task score. Evaluate paired score differences with confidence intervals across episodes. A reduction in visual passes alone establishes a compute saving and requires a separate communication measurement.

| Benchmark and pilot scope | Measured task outcome | Communication or computation | Interpretation |
|---|---|---|---|
| MultimodalGame adaptation, 29 six-choice RGB items | Direct identification and receiver-led questioning both scored 26/29 | 68.03 vs 94.66 bytes per item | Asking gave no accuracy gain over the matched identification prompt |
| CoDraw, offline stopping on 227 test dialogues | Learned stopping 2.329 vs random allocation 2.287 scene similarity | Both 313.12 bytes in expectation | Gain +0.041. Paired 95% image-bootstrap interval from -0.011 to +0.092 |
| Iconary, offline redraw allocation on 306 games | Mean recoveries: one read 102.2, two reads 103.0, adaptive 101.6 (five seeds) | Both 153 redraws. Mean passes 1.00 vs 2.37 | Adaptive reading gave no gain over one pass |
| CerealBar, offline first follower move | Confidence-based requests 57.35% vs random requests 55.94% | Both 44.63 bytes per instruction in expectation | Four-word prefix alone reached 56.70% at 18.94 bytes |
| OvercookedV2, 12 three-order episodes | Silent 12/36. Both RGB relay policies delivered 36/36 | Every order: 36 one-bit packets. On change: 24 packets in 36 slots | Three mean RGB values already suffice for 36/36. Adaptive detail adds no deliveries |
| OvercookedV2, private RGB tint stress test | Coarse 18/36, full 36/36, adaptive 31/36, episode-matched random mean 30/36 | All sent 36 bits. Adaptive and random used 20 fine reads | Episode-matched random mean 30/36. On 12 fresh seeds: adaptive 30/36 vs random 29.67/36 |
| TeamCraft Build, seeds 1 and 3 | Official Minecraft reset and one no-op step completed on both 5-block and 12-block scenes. A seed-3 action probe placed two correct blocks, reward 2/12 | Each agent received its own 480×640 RGB and assigned private target views. One full-frame JPEG relay cost 48,322 and 51,465 bytes | Probe actions used answer-key coordinates. Runtime and interaction verified; no building policy or AdaLoop comparison yet |
| COMBO TDW-Game, puzzle seed 3299355 | Fixed direction 5/7 at 30 steps. Local rerouting 7/7 in 10 steps. Joint intent and single visual read 7/7 in 9. Fixed second read and adaptive read 5/7 at 30 | Local 0 bits; joint 18; single 20 with 2 reads; repeated and adaptive 116 with 4 uncached reads | RGB vote changed none of the 18 agent actions versus joint intent in the single-read run. Repeated voting induced persistent joint waiting |
| COMBO TDW-Game, puzzle seed 2602065 | Fixed direction 6/7 at 30 steps; joint intent completed 7/7 in 11 steps | Fixed direction 0 bits; joint intent 22 bits | Local rerouting reached 6/7 after 10 steps before job failure. The single-read visual run made no visual reads through six issued actions and was stopped at 5/7 after step five; no final outcome |
| COMBO TDW-Cook, seed 3299355 | After three actions, default 0/5 and 1/3 plate prefixes. At four steps, always-help, visual single-read, and visual adaptive all reached 1/5 and 1/3 without full success | Default and always-help 0 bits; visual single-read 8 bits and 8 reads; visual adaptive 8 bits and 16 reads | Single-read, adaptive, and always-help took the same eight agent actions. Extra visual reads added no progress; the fixed two-read run timed out before its fourth outcome |
| PARTNR, household coordination | Replication: adaptive detail 87.73%, matched random 87.80%, coarse 87.98% | Adaptive and coarse each used 1,208 bits with change flags | 740 frames on 16 new routes in one house. Initial adaptive advantage did not replicate |
| MaRiO, 20 paired questions | Silent, revision, targeted question: 10/20 each. Rotated questions: 9/20 | 0, 75.7, 52.1, and 57.4 bytes per item respectively | Question–reply shortened messages relative to revision. Silent accuracy matched both |

In both COMBO tasks, the binary message generator sees only its own 128-by-128 RGB camera and a task prompt. Both action planners also consume simulator object names, IDs and positions. This tests the incremental value of a private-camera message with structured state available for action selection.

Two further GPU pilots were stopped to keep resource use bounded. On puzzle seed 2602065, the single-read policy issued six actions without invoking its visual model, so it had not tested visual communication. On TDW-Cook, an on-demand policy issued the same first eight agent actions as always-help and had used one visual read by the fourth action, but the fourth simulator outcome had not returned when the job was stopped. Neither censored run is counted as a completed result.

On puzzle seed 3299355 the fixed two-read policy first waited jointly at step 3. Both agents were still waiting at step 30. Repeated votes count toward channel traffic even when an identical private image reuses a cached prediction. The two-read policy revises a frozen model’s answer via a second prompt. An offline codec reconstructed all 60 intent flags from four update bits on synchronized slots with observable silence. Keeping all 56 vote bits gives 60 payload bits versus 116 originally. Charging a one-bit presence header for each intent slot instead gives 120 bits. Individual vote values were not logged, so vote compression was not evaluated.

TDW-Cook scores each plate by the longest recipe prefix stacked in order, checking ingredient identity, distance to the plate and increasing height. Team success requires both plates to match their complete recipes. On seed 3299355 the targets are five and three ingredients. The default and always-help planners already diverged on the first pickup (burger bottom and black bread slice respectively) with zero transmitted bits. We use both as controls when attributing gains to a visual message. At the second completed action the default planner had stacked one of three ingredients on plate 2, while always-help had moved the black bread to the cutting board and had zero correct layers on either plate. Both returned a step reward of -60. The prefix scores distinguish immediate plating from preparation for handoff. In the first single-read decision, both agents requested help (two bits, two visual reads). Flipping the incoming bit on a copy of each planner left agent 0 waiting and changed agent 1’s planned pickup from black bread to burger bottom. Always-help produced the same actual joint action with zero messages. At the second decision both agents again requested help, but flipping either incoming bit preserved both action prompts (wait and place bread on the cutting board). Across the first two decisions only one of four recipient actions changed under a flipped bit. The single-read exchange used four bits and four visual reads. At step four, visual single-read, adaptive, and always-help had identical action sequences and plate prefixes [1, 1]. Single-read spent eight message bits and eight model reads; adaptive spent eight bits and sixteen reads.

In CerealBar, a ridge classifier trained on 1,124 instructions from 59 games predicted the first follower move on 2,305 instructions from 122 held-out games. The receiver requested the remaining words when its top-two score margin fell below or equalled the training median for eligible prefixes. Each request cost one byte. Against random requests matched to mean test bytes, the gain was 1.42 percentage points (95% game-bootstrap interval 0.34 to 2.48 points, conditional on the fitted policies). The four-word prefix alone was more economical. This replay measures text-conditioned action prediction. Visual reinspection and team outcomes require online trials.

In Iconary, the second recurrent read changed 2–5 of 153 redraw allocations per seed. The paired net gains in recorded recoveries were 2, 1, 1, 0 and 0 on the same 306 games. These outcomes use logged next-round guesses and icon geometry.

A one-position rotation of the 20 requests kept their length distribution and reply prompt fixed. Targeted requests gained one correct answer relative to this rotation. On the same 20 MaRiO items, questioning corrected one silent error and lost one previously correct answer. Nine items were correct under both policies and nine were wrong under both. Relative to a single generic message, questioning corrected three errors and lost one correct answer. MaRiO tests the value of exchanging visual evidence with fixed observations. The kitchen, puzzle and household environments additionally measure how messages change subsequent actions and observations.

The released CoDraw human–machine evaluation transcripts provide a reference for dialogue length. Across all 6,012 entries in the transcript file's summary, the recorded round count averages 6.89, with a median of 7 and a range of 2–22. This descriptive statistic pools partner conditions. Paired policy evaluation will additionally measure reconstruction quality at each communication budget. [CoDraw evaluation transcripts](https://github.com/facebookresearch/codraw-models/blob/master/transcripts-eval-v1.json)

An offline replay pilot used complete dialogues in the first 17,555,045 bytes of the release. We retained the 1,102 dialogues with a recorded similarity score by round two. Each cap uses the same dialogues and carries the last available score forward if the conversation ended early. Bytes count UTF-8 message contents in both directions.

| Maximum recorded rounds | Mean scene similarity | Mean transmitted bytes |
|---:|---:|---:|
| 2 | 1.187 | 124.93 |
| 4 | 2.336 | 297.05 |
| 8 | 3.076 | 475.93 |

These figures describe replay of the logged partners on a file-order subset. Evaluating adaptive visual passes requires fresh partner outputs under the same budgets.

A ridge regression pilot predicts the recorded gain in similarity per additional byte between rounds two and six from visible clipart count and dialogue lengths at round two. We split by image ID into 655 training, 220 validation and 227 test dialogues. Validation selected the stopping threshold closest to the four-round baseline's average byte count.

| CoDraw replay policy | Test similarity | Mean payload bytes |
|---|---:|---:|
| Fixed four rounds | 2.311 | 292.07 |
| Learned choice of two or six rounds | 2.329 | 313.12 |
| Random choice of two or six, matched in expectation | 2.287 | 313.12 |

The learned gate gained 0.041 similarity over the random mixture at equal expected bytes. The random mixing probability was interpolated on the test-set cost curve. This exploratory comparison uses logged drawings, structured clipart counts, and one split. Testing recurrence on RGB requires a separate model experiment.

Iconary replay used 852 complete games from the first 2,000,001 bytes of the official in-domain test JSON. A phrase counts as recovered when a logged guess exactly equals the target word sequence. Each drawing may receive multiple guesses.

| Maximum drawings shown | Exact phrase recovery | Mean guesses |
|---|---:|---:|
| 1 | 51.06% | 3.76 |
| 2 | 73.00% | 4.81 |
| Full recorded game | 77.23% | 5.07 |

This file-order subset measures the observed opportunity for additional interaction with the logged drawers and guessers. It does not isolate the effect of an adaptive encoder.

| Iconary redraw allocation on 306 eligible test games | Redraw requests | Exact recoveries per eligible game |
|---|---:|---:|
| Uniform random selection (expectation) | 153 | 30.56% |
| Learned ranking | 153 | 34.31% |

We fit a ridge model on 288 eligible training games using first-drawing icon counts, guess count, feedback counts, and the phrase template. Eligible games had an unsuccessful first drawing and a logged second drawing. The model ranks the test cohort and allocates half the games a redraw. This offline comparison matches redraw count. Byte costs vary with the drawing and guesses. The logged second-round outcome includes all guesses for that drawing. Deploying the policy online would require calibrating a threshold without access to the test cohort.

A controlled spatial readout pilot added four features to the Iconary ranking model. Starting at the canvas center, a fixed Gaussian attention rule averages icon positions and sizes and recenters the next read on the weighted position. We refit the same ridge architecture at each depth on the same training games.

| Spatial reads per drawing | Requests | Recoveries among 306 games |
|---|---:|---:|
| One | 153 | 104 |
| Three, shared attention rule | 153 | 104 |
| Original count and feedback features alone | 153 | 105 |

Additional spatial reads yielded zero aggregate gain at this budget. The attention rule uses structured icon geometry and fixed weights. A learned partner-conditioned visual recurrence remains untested by this ablation.

On the complete official CerealBar test split, 122 recorded human games produced 2,590 leader instructions. Per game, the means were 21.23 instructions, 1,305.63 UTF-8 instruction bytes and 7.959 team points. Byte counts cover instruction text only. These observations define a human reference for later policy rollouts.

| CerealBar first follower move, offline | Accuracy | Mean instruction bytes |
|---|---:|---:|
| Training-set majority action | 38.00% | 0 |
| Ridge classifier on instruction words | 55.31% | 64.50 |

Training used 1,124 instruction–action pairs from 59 complete games in the training prefix. Evaluation used 2,305 pairs from all 122 official test games. A pair links a leader instruction to the first subsequent follower movement carrying that instruction ID. Neither predictor observes the board. This diagnostic measures information in the message and leaves closed-loop game score and visual recurrence to the policy evaluation.

On MaRiO item 983, two copies of Qwen2.5-VL-3B-Instruct shared weights and observed separate RGB views. The receiver answered correctly in silence, incorrectly after a 96-byte message, and correctly after the sender reread its image and revised the 96-byte message. This single paired example verifies inference and illustrates that a message can hurt. The second read uses a separate generation call.

| MaRiO, 20 paired two-agent questions | Correct | Mean transmitted bytes | Sender visual calls |
|---|---:|---:|---:|
| Silent | 10/20 | 0 | 0 |
| Single read | 8/20 | 91.7 | 1 |
| Reread and revise | 10/20 | 75.7 | 2 |
| Receiver asks, sender replies | 10/20 | 52.1 | 1 |

The sample takes the first four eligible two-view items per skill from the first 100 official test rows and includes the original smoke-test item. Both communicating policies have a 96-byte cap. Revision corrected two single-read errors and introduced zero new errors (two-sided exact paired sign test, p = 0.50). At this sample size, revision matches silent accuracy and uses an extra sender call relative to a single read. Scores apply to prompt-level rereading with frozen Qwen2.5-VL-3B, not learned adaptive encoder depth.

In the bidirectional condition, the receiver saw its own view before asking a question of up to 32 UTF-8 bytes. The sender saw its own image and replied within the remaining allowance. The receiver read its image again to answer. This used three visual calls per item in total, matching the revision condition. Question and reply together used 23.6 fewer bytes on average. Relative to revision, asking corrected one item and lost one. Silent accuracy was also 10/20.

A centralized Qwen2.5-VL-3B control received the two original RGB views in order, with the same question and answer choices. It answered 8/20 correctly. Relative to the single-view silent receiver (10/20), adding the second image corrected one item and changed three correct answers to errors. This control measures realized multi-image performance, with unrestricted access to the second image.

| Six-choice reference game, 29 paired exemplars | Correct | Mean message bytes |
|---|---:|---:|
| Silent | 4/29 | 0 |
| Single visual description | 23/29 | 93.21 |
| Reread and revise description | 22/29 | 95.72 |
| Receiver prompt plus identification reply | 26/29 | 94.66 |

Each item uses one public ImageNet exemplar, its official MultimodalGame class description, and five sampled distractor descriptions. This adaptation uses frozen Qwen2.5-VL-3B agents and a 96-byte cap. The receiver sees definitions and text only. Visual communication raised accuracy from 13.8% to 79.3%. Reinspection corrected one error and introduced two. There is one image per included class, limiting generalization to unseen exemplars.

The bidirectional arm counts both the receiver’s candidate-conditioned prompt and the sender’s reply. Its instruction also explicitly asks the sender to identify the animal. This wording difference is a potential confound relative to the single-description arm.

| Iconary learned attention depth | Recovered games at seeds 0–4 | Mean recovered / 306 | Redraws |
|---|---|---:|---:|
| One read | 103, 104, 102, 102, 104 | 103.0 | 153 |
| Three reads | 103, 102, 104, 102, 100 | 102.2 | 153 |

The guesser's feedback counts initialize a hidden state. Each pass attends to the positions and sizes of visible icons and updates that state through the same GRU cell. Each depth was trained independently on 288 games for 100 epochs at each seed. Three reads reduced the mean recovery rate by 0.26 percentage points relative to one read. These seeds vary initialization on one fixed file-order sample. The comparison tests learned attention over structured drawings at fixed depth.

| Iconary, same deeply supervised checkpoint per seed | Mean recovered / 306 | Mean attention passes |
|---|---:|---:|
| Stop after one pass | 102.2 | 1.000 |
| Always take three passes | 102.4 | 3.000 |
| Stop after two when probability changes by at most 0.02 | 101.6 | 2.373 |

Each seed trained one shared GRU with redraw-outcome supervision at all three depths. Inference reuses the hidden state and runs the third pass only on active examples. All arms allocate exactly 153 redraws on the same 306 games. Relative to fixed three, stability stopping reduced attention passes by 20.9% and lost 0.8 recoveries on average. A single pass used less computation and recovered more phrases than stability stopping in this pilot. Pass counts measure attention updates on structured icon features, not wall time or bytes.

On grounded_coord_simple, two uniformly random agents completed one 100-step episode on CPU (seed 42). Each received zero cumulative reward with zero communication bits. Each native observation had shape 5 × 8 × 40. To avoid an unrelated MuJoCo plugin import on macOS, the run loaded the official kitchen module and its base environment directly. This checks execution only.

| OvercookedV2 grounded_coord_simple, seeds 0–11 | Episodes with correct delivery | Bits per episode |
|---|---:|---:|
| Fixed recipe, silent | 8/12 | 0 |
| Scripted recipe indicator relay | 12/12 | 1 |

Both arms execute the same 75-step policy, with the cook's ingredient choice set by the message or a fixed default. The sender reads the public indicator cell in its room from the structured observation. The cook has no observation input. Eight sampled recipes matched the default. Every correct dish earned 20 team reward. This diagnostic verifies that recipe information can alter actual deliveries. The hand-coded relay saturates the two-recipe layout, so success here alone cannot establish a learned visual-loop advantage.

A matched identification instruction without a receiver question also recovered 26/29 referents, averaging 68.03 bytes versus 94.66 for question plus reply. Asking corrected one item and lost one. The advantage over generic description does not persist against the identification control.

| OvercookedV2, three delivery attempts per episode | Bits per episode | Correct deliveries across 12 episodes |
|---|---:|---:|
| Silent, default recipe | 0 | 12/36 |
| Relay first recipe only | 1 | 20/36 |
| Relay before each attempt | 3 | 36/36 |
| Learned RGB relay before each attempt | 3 | 36/36 |

The official simulator sampled a new recipe after each correct delivery. All policies started from the same 12 seeds and used the same cooking routine. Later orders depend on earlier successful deliveries, so policies can encounter different recipe sequences. These are scripted communication controls on structured observations.

The RGB sender fit two mean pixel templates on 32 reset seeds (100–131), using the simulator recipe as a training label. At each test order it classified the left four columns of the official kitchen rendering by nearest template and sent one bit to the scripted cook. It delivered all 36 orders on seeds 0–11. Training and testing share the layout and camera, so this establishes a ceiling for this fixed-view pilot only.

For the CoDraw stopping comparison, we resampled the 144 distinct held-out images with replacement 5,000 times, keeping dialogues from the same image together. Each replicate re-matched the random policy to the learned policy’s expected bytes. The interval is conditional on the fitted stopping rule.

PARTNR validation episode 0 requires three separate is_on_top predicates for the candle, candle holder and plant on the same table. All three must hold at termination. The episode imposes no placement order. The visibility results below evaluate observations from this household and do not score those terminal predicates.

For PARTNR visibility, silent accuracy was 87.34% and time-shuffled partner messages scored 81.79%. A ridge gate fit on four calibration routes requested 94 of 186 held-out frames. Random requests matched that exact count in each of 1,000 permutations.

On OvercookedV2 grounded_coord_simple, the sender classified each order from either three channel means or the full private RGB crop. Templates were fitted on reset seeds 100–131, and an adaptive fallback used a score-margin threshold calibrated on seeds 132–163. All three policies sent 36 bits and delivered 36 orders on seeds 0–11. Coarse-only, full-detail and adaptive used full pixels for 0, 36 and 36 decisions. Pixel input was rendered for all conditions, so these counts refer to classifier input detail. We separately perturbed the private RGB observation with channel offsets up to 3% of the intensity range. On the same orders, the adaptive fallback recovered 13 deliveries over coarse input and exceeded the matched random mean by two deliveries. The 20 random allocations reuse the same episodes. They measure variation in read timing, not generalization across kitchens. Across the 12 reset seeds, adaptive delivery counts exceeded the per-seed random mean on 6, tied on 2, and fell below it on 4. This comparison fixes the overall read budget across seeds. Matching read counts within every episode and randomizing only their timing yielded 30.1/36 deliveries (range 28 to 33 across 20 allocations). Exhaustive enumeration of the 6,561 equally likely episode-matched schedules gave exactly 30.0 deliveries on average (range 26 to 33). Of these, 2,304 matched or exceeded the adaptive score of 31. With templates and threshold frozen, seeds 12–23 gave coarse 21/36, fine 36/36 and adaptive 30/36 at 20 fine reads. Among all 59,049 episode-matched schedules, mean deliveries were 29.67 and 32,832 matched or exceeded 30.

In the PARTNR sender-depth comparison, B used a classifier over a 4-by-4 RGB grid, then optionally evaluated an 8-by-8 grid from the same frame. A always used the fine classifier. The query threshold used only calibration routes. All policies sent three bits per frame. Coarse alone scored 93.63%, adaptive refinement 94.43%, and random refinement 94.00% across 1,000 permutations. Feature extraction was precomputed, so this comparison measures prediction quality and selected reads, with runtime savings unmeasured.

Resetting receiver memory per route and sending a one-bit update flag every frame plus three prediction bits on changes reproduced every original packet exactly. Coarse, fine and adaptive predictions required 285, 315 and 303 bits across 186 frames, including the initial updates on four routes. The savings arise from temporal coding. No classifier was retrained for this comparison.

With classifiers and calibration rules fixed, 16 additional routes (seeds 200–215) gave 740 paired frames. Silent visibility accuracy was 73.88% and a fine three-bit relay scored 87.66%. The learned request rule scored 83.77% versus 80.19% for matched random requests (335 requests). Adaptive sender detail scored 87.73% versus 87.80% for matched random detail (376 second reads). These within-house tests use the same three objects and offline trajectories.

We also replayed each of the 16 new PARTNR routes as three separate target searches. The receiver stopped at its first positive prediction, using the same 16-pixel visibility criterion as training. Every target became visible on every route. Correct first reports were 16/48 for silent, 10/48 for coarse relay, 13/48 for fine relay and 13/48 for adaptive relay. Each remaining search stopped on a false report. Each communicating sender transmitted one target-specific bit per visited frame. Adaptive relay used 864 bits across searches and fine relay used 851. No route changed before the stop. This probes sequential decision costs on replayed observations.

On TDW-Cook, two receivers predicted partner action type at each of six consecutive decisions. Silent, single-read and revised reports each predicted 3/12 correctly. Mean transmitted bytes were 0, 30.50 and 29.33. One player waited on all six decisions, so always predicting wait scored 6/12. The prompt policies did not control the simulator in this test.
