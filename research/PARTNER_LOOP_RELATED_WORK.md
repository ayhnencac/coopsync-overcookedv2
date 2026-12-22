# Related work for the RGB pointer-chain project

Updated 2026-12-04. This note compares the current course project with primary
papers. It does not claim a first-of-its-kind benchmark or method.

| Work | Relevant mechanism or setting | Difference from this project |
| --- | --- | --- |
| [AdaLoop (Han et al., 2026)](https://arxiv.org/abs/2610.21323) | Repeats question-conditioned transformations inside a frozen pretrained VLM vision encoder; supervises the **final answer at each loop depth** and can stop when answers stabilize. | Our question is another agent's RGB glyph and short text; we train a small query-state model from scratch, and our strongest pointer-chain result uses **simulator-provided visual-location labels**, which AdaLoop does not require. |
| [Evtimova et al. (ICLR 2018)](https://openreview.net/pdf?id=rJGZq6g0-) | Multimodal, bidirectional, variable-length referential game with visual and textual observations; jointly trains two communicating agents. | Multi-step multimodal referential communication is established. Our controlled channel sends an RGB request and an RGB crop, and we isolate sender visual computation while keeping B fixed. |
| [CoDraw (Kim et al., ACL 2019)](https://aclanthology.org/P19-1651/) | Teller describes a private clip-art scene to a Drawer through language; evaluates scene reconstruction and cross-play. | Shows grounded asymmetric collaboration, while our outcome is candidate selection after an adaptive RGB request/reply and controlled visual pointer tracing. |
| [Iconary (Clark et al., EMNLP 2021)](https://aclanthology.org/2021.emnlp-main.141/) | Drawer arranges icons; Guesser iteratively guesses phrases, mixing visual/symbolic communication. | Establishes interactive multimodal game design. Our images carry low-level RGB attributes and pointer evidence, and ablations hide the selected tile index so payload pixels are necessary. |
| [COMMA (Ossowski et al., TMLR 2025)](https://arxiv.org/abs/2410.07553) | Asymmetric multimodal puzzle agents communicate through language and act in an environment. | Supports the importance of separate private observations and communication cost. Our small synthetic game isolates what text, request image, reply pixels, and visual intermediate training each contribute. |
| [VisualThink-VLA (Gao et al., 2026)](https://arxiv.org/abs/2605.30011) | Uses compact intermediate visual evidence to guide embodied action with attention to latency. | Intermediate visual guidance is not new by itself. Our question is its effect on a partner's downstream decision in a bounded multimodal communication channel. |

## Positioning and experimental consequences

The closest architectural inspiration is AdaLoop, but its paper explicitly
states that its training needs **only final-answer annotations**, with no
intermediate visual targets (PDF §3.3). Our positive pointer-chain result is a
different supervision regime: the simulator marks the glyph, the direction
selected pointer, and the second pointer. The same inference model trained on
final answers alone remained around 64% at 4,000 and 20,000 updates; correct
location supervision yielded about 99%. Thus we can claim a controlled benefit
of **visual intermediate supervision for a learned loop**, not that AdaLoop's
final-answer-only method transfers unchanged. The explicit text-conditioned
two/three-pass stop rule is also different from AdaLoop's answer-stability stopping rule.

Multimodal multi-step games, adaptive questions, and visual CoT all have prior
art. The course-project contribution is a compact **payload-essential** RGB
environment with two private views and explicit controls for text direction,
hop count, request image, returned pixels, and visual reasoning locations. The
target is sampled after candidate scenes are generated, the receiver never
sees A's selected tile index, and it chooses its second request after the first
reply. This supports attribution within the simulator. It does not establish
natural-image transfer, learned free-form language, jointly trained agents, or
an advantage over all possible architectures.

## Design choices borrowed from the literature

1. Separate private observations and role-specific interfaces, motivated by
   CoDraw and COMMA.
2. Keep communication interactive and report the effect of fixed versus
   adaptive follow-up questions, motivated by multi-step referential games and
   Iconary.
3. Compare loop depth, model capacity, intermediate supervision, stopping
   policy, and cost, motivated by AdaLoop and visual-intermediate work.
4. Report held-out scene seeds, unseen RGB palettes, disjoint glyph identities,
   shuffled intermediate labels, and oracle ceilings so the claim is tied to
   the evidence rather than to the task description alone.
