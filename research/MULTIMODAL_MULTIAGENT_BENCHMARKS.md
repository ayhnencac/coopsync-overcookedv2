# Multimodal multi-agent cooperation: benchmark survey

Updated 2026-12-04. Focus: what each environment tests, and how it differs from our current two-turn RGB pointer-chain game.

| Environment | Roles and observations | Interaction and outcome | What it would test for us |
| --- | --- | --- | --- |
| [Emergent Communication in a Multi-Modal, Multi-Step Referential Game](https://openreview.net/pdf?id=rJGZq6g0-) (ICLR 2018) | Sender and receiver see different modalities of an object | Bidirectional, variable-length communication to identify the object | Closest conceptual ancestor to our current game; interaction is richer, but still an identification task. |
| [CoDraw](https://aclanthology.org/P19-1651/) (ACL 2019) | Teller sees a target scene; Drawer builds a scene from clip art | Multi-turn language, drawing actions, final reconstruction | Adds visual creation and cross-partner evaluation; communication is mainly text. |
| [Iconary](https://aclanthology.org/2021.emnlp-main.141/) (EMNLP 2021) | Drawer composes visual icons; Guesser sees revisions | Repeated drawing and guessing, phrase identification | Genuine visual messages and feedback, but the common goal is still guessing. |
| [CerealBar](https://aclanthology.org/D19-1218/) (EMNLP 2019) | Leader and follower have different viewpoints and actions in a card world | Situated instructions, movement, changing cards, shared reward | A useful middle ground: visual environment, physical actions and extended dialogue. |
| [OvercookedV2](https://arxiv.org/abs/2503.17821) (2025) | Two cooks, asymmetric information and stochasticity | Joint cooking and delivery over long episodes; zero-shot partner coordination | Strong lightweight cooperation reference. An RGB observation and bounded multimodal-message wrapper would be our adaptation, not a native claim about the benchmark. |
| [TeamCraft](https://arxiv.org/abs/2412.05255) (ICLR 2025) | Two to four Minecraft agents with RGB cameras, inventories and multimodal target views | Agents place and clear blocks, farm or smelt in a persistent shared world | Best primary test: real RGB, 5–12 block builds in the released 250 build configurations, measurable team progress and a private-view communication wrapper. |
| [COMBO / TDW-Cook and TDW-Game](https://arxiv.org/abs/2404.10775) (ICLR 2025) | 2–4 agents with egocentric visual views | Joint actions, recipes or puzzles, online planning and visual world dynamics | Strong example of truly embodied RGB collaboration, with substantially higher simulator and modeling cost. |
| [PARTNR](https://arxiv.org/abs/2411.00081) (2024) | Human–robot agents with household perception and different capabilities | Spatial/temporal household tasks, planning, action and recovery | Realistic long-horizon cooperation and heterogeneous skills; too broad for a small controlled vision-loop pilot. |
| [COMRAD](https://lmbored.github.io/comrad_site/) | First-person cooperative Doom agents with distinct roles and visual observations | Fast action and coordination under time pressure | Candidate for testing whether request-conditioned visual reads help when decisions are urgent; an RGB message channel would be our addition. |
| [MaRiO](https://arxiv.org/abs/2611.10344) (NeurIPS 2026) | Independent viewpoints of a shared visual scene | Cross-agent spatial and geometric reasoning | Direct test of view alignment, but primarily a reasoning benchmark rather than an interactive action game. |

## Common design properties

1. **Information asymmetry:** agents see different views, goals, tools or capabilities.
2. **Shared consequential goal:** both agents act toward a measurable world outcome, not only a one-shot label.
3. **Closed-loop interaction:** messages alter later observations or actions; failures can be corrected.
4. **Partner uncertainty:** policies must cope with different partner behaviors, not only a fixed scripted collaborator.
5. **Communication tradeoff:** cost, bandwidth or timing makes message selection meaningful.
6. **Generalization:** held-out scenes, layouts, viewpoints, objects and partners are separate axes.

These are a synthesis of the cited tasks, not a claim that every benchmark implements every property.

## Assessment of our current task

The pointer-chain game has asymmetric RGB observations, two adaptive turns, a bounded RGB reply, and leakage controls. It is useful as a **mechanism test**: the learned sender needs scene-aligned intermediate visual supervision to follow a partner-specified chain. It does not yet test long-horizon joint action, changing world state, partner diversity or a learned receiver. Accuracy is near ceiling with supervised intermediate labels. It should be presented as a controlled subtask rather than a complete benchmark of multimodal cooperation.

## Recommended course-project extension

Use **TeamCraft Build** as the main interactive environment and COMBO TDW-Game/Cook as secondary controls. The TeamCraft wrapper assigns the three target-view RGB snapshots asymmetrically, gives each agent only its own live camera and inventory, and hides the central target voxel state from policies. Agents can request or send encoded RGB crops through a measured byte-budget channel. Build actions alter the Minecraft world; the official evaluator measures correct blocks and task completion. Report both, because the published full-data TeamCraft-VLA-7B decentralized building model achieved 0% full completion and 38% subgoal success on the standard test split ([paper, Table 6](https://xfgao.github.io/paper/Arxiv2024_TeamCraft.pdf#page=15)). Our split-view protocol changes the observations, so these published figures are context rather than a matched baseline.

The AdaLoop-inspired module should keep spatial features from each private view and repeatedly condition region selection on the teammate's visual request. A small learned crop selector and stop head choose what image pixels to send and when another pass is useful; the base action policy can remain frozen for a course-scale experiment. Compare no message, text, symbolic label, full RGB view, one-pass crop, and adaptive crop at measured byte budgets on paired seeds. Use held-out shapes and materials, and include action steps and model reads in the efficiency measure. The synthetic pointer chain remains a mechanism diagnostic for this visual loop.

The official TeamCraft runtime has now completed reset and one step on a five-block and a twelve-block build with 480×640 private RGB observations. An answer-key two-block action probe on the twelve-block scene raised reward to 2/12; it verifies physical interaction, not learned performance. A building-policy comparison remains open. COMBO TDW pilots have used frozen VLM-derived one-bit votes; they have not shown a reliable gain from repeated visual reads and should not be reported as image transmission.
