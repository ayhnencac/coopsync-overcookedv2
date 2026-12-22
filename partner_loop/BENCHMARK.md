# Partner-conditioned RGB referential game

## Agent protocol

Sender A privately observes four RGB tiles. Receiver B sees four (or eight) separately rendered candidate scenes and the available visual requests. B sends one request at a time. A may send **one RGB tile** per turn; it cannot transmit the whole scene. In the payload-essential variant, B receives the crop pixels without the tile index. B updates candidate scores, chooses the next request from its current belief, and finally selects a candidate. Both agents receive the same terminal reward: 1 for the correct candidate, otherwise 0.

The stateful APIs are `AdaptiveRGBGame` in `env.py` and `TreeRGBGame` in `env_tree_8.py`. Sender observations contain the private RGB tiles and current request. Receiver observations contain candidate RGB scenes, current scores, stage, and available request options. In `visual64`, the request also includes an RGB glyph image. Hidden target labels and true sender locations are held by the harness for supervised training and evaluation; they are not returned by `observe()`.

## Target-independent candidate construction

For every episode, the generator samples the candidate latent scenes **before** sampling a uniformly random target label. Each candidate has one active queried mark or matching glyph for every request. Candidate renders use independent exposure and pixel noise. The source is rendered from the selected candidate's latent scene. Because the candidate set is drawn before the target, candidate-only decisions have population accuracy 1/K for K candidates. The original adaptive generators lacked this property and are development archives only.

For the four-candidate binary tree, request 0 separates candidates {0,1} from {2,3}; request 1 resolves {0,1}; request 2 resolves {2,3}. B chooses request 1 or 2 after the first RGB reply. For the eight-candidate tree, seven potential requests form three levels; B chooses its second and third requests after preceding replies. Queries use distinct mark positions within an episode. Fixed later requests cannot resolve all candidates.

## Task variants

| Variant | Candidate count | Turns | Sender RGB tile | Request from B | Chance |
| --- | ---: | ---: | --- | --- | ---: |
| `symmetric64` | 4 | 2 | 16×16, 64 mark positions | Symbolic mark index | 25% |
| `symmetric256` | 4 | 2 | 32×32, 256 mark positions | Symbolic mark index | 25% |
| `tree_8` | 8 | 3 | 16×16, 64 mark positions | Symbolic mark index | 12.5% |
| `visual64` | 4 | 2 | 16×16, 64 glyph positions | Mark index and 8×8 RGB glyph image | 25% |
| `visual_search_16` | 4 | 2 | 16×16, sixteen 4×4 glyph patches | RGB glyph image only | 25% |
| `visual_search_payload` | 4 | 2 | 16×16, sixteen 4×4 glyph patches | RGB glyph image only | 25% |
| `visual_search_payload_8` | 8 | 3 | 16×16, sixteen 4×4 glyph patches | RGB glyph image only | 12.5% |
| `visual_pointer_payload` | 4 | 2 | 16×16, sixteen 4×4 glyph patches | RGB glyph + LEFT/RIGHT text | 25% |
| `visual_pointer_payload_v2` | 4 | 2 | 16×16, sixteen 4×4 glyph patches | RGB glyph + LEFT/RIGHT text | 25% |
| `visual_pointer_chain` | 4 | 2 | 16×16, sixteen 4×4 glyph patches | RGB glyph + LEFT/RIGHT + one/two hops | 25% |

The `visual64` sender must compare the partner's RGB glyph with four private tiles. At the requested position, one tile holds the matching 2×2 glyph and the other three hold glyphs differing by one bit. The glyph image is rendered separately from the tiles. B's reply-only scorer compares the requested local RGB patch after subtracting each tile's mean color.

In `visual_search_16`, the request contains **no coordinate**. A searches sixteen glyph positions in each tile for the RGB clue. B estimates the relevant position from its candidate images and clue, then updates candidate scores using only the received crop at that estimated position. The [stateful game](env_visual_search.py) does not expose the generator's hidden position in either agent observation. The visual glyph has sixteen binary pixels, making accidental background matches rare; candidate distractors differ by one pixel at the relevant position.

`visual_search_16` gives B the sender's chosen tile index in its score update. Because that index can identify the candidate, this variant tests A's visual search but does not prove B needs crop pixels. `visual_search_payload` fixes this: every candidate places each query glyph in the same tile, and candidate identity differs only in a visual attribute adjacent to the glyph. The [payload game](env_visual_search_payload.py) sends only RGB crop pixels to B; it infers the glyph tile and position from its own images and reads the attribute from the crop. Blanking the reply removes target information. This is the main multimodal communication protocol.

The [eight-candidate extension](visual_search_payload_8.py) preserves the payload-essential rule and gives B seven RGB clue options arranged in a three-level binary request tree. B chooses its second and third glyphs from preceding replies. Its [receiver](visual_search_payload_8_eval.py) uses only the RGB clue, candidate images, and returned crop pixels.

In `visual_pointer_payload_v2`, B's request combines a visual glyph with the text word `LEFT` or `RIGHT`. A locates the glyph, reads the neighboring patch in the specified direction as a pointer to another tile, and returns that tile's RGB image. **Both sides have valid pointers to different tiles**; the text word selects one. Candidate identity resides in the reply pixels, not the tile selection; B infers the pointer from candidate images. The [stateful API](env_visual_pointer_payload_v2.py) returns no tile index to B. The two-word vocabulary is structured text rather than free-form language. The first `visual_pointer_payload` generator left the unrequested side as random background and is retained only as a development diagnostic because pointer appearance might reveal the direction.

In `visual_pointer_chain`, the second text token chooses whether A returns the first pointer's tile or follows that tile's RGB pointer at patch 15 and returns the second tile. B has the same information in its candidate scenes and receives only A's RGB reply. The [stateful wrapper](env_visual_pointer_chain.py) exposes separate agent observations and RGB-only replies; a 128-scene online/offline oracle replay passed. The structured baseline explicitly implements the second-pointer routing, while the recurrent attention baseline must learn it from spatial tokens and training labels. The `avoid_self_pointer=True` stress option forces the second pointer to a different tile, making the one/two-hop word always change the destination. `glyph_parity=0/1` makes disjoint integer-ID families but shifts the lowest patch bit across train/test. `glyph_popcount_parity=0/1` makes disjoint families with balanced individual patch bits for a cleaner identity holdout.

## Learning and controls

Sender models learn the tile action from generator labels, then play with a fixed receiver. The core comparison places partner conditioning after a pooled visual embedding, in an intermediate visual feature map, or after retained spatial tokens. Models in each placement pair have the same modules and trainable parameter count. A weight-tied recurrent body tests one versus multiple visual passes. A local RGB glyph matcher is a strong reference that explicitly retains the requested patch; its coordinate-to-pixel lookup is task-specified and is **not** evidence of learned open-ended search.

Primary metric is final candidate accuracy on unseen scene seeds. Secondary metrics are sender tile-location accuracy, first-turn group accuracy, fixed-branch accuracy, shuffled-request or shuffled-glyph accuracy, candidate-only chance, and oracle-sender ceiling. A variant is informative only when candidate-only decisions are at chance and the oracle receiver ceiling is substantially above the learned models. Noise and palette sweeps test appearance robustness. Report each training seed and aggregate across held-out test seeds; do not treat repeated test scenes as independent training replications.

## Reproducibility and storage

All generators take explicit seeds and return independent train/test episodes. Slurm recipes in this directory run one assigned H100 per job. Before training or evaluation, each recipe verifies the actual Ceph mount, free capacity, a writable path, GPU occupancy, and routes caches, checkpoints, outputs, and temporary data to Ceph. Storage monitors record both Ceph and node root usage. Raw checkpoints and generated episode payloads stay on the remote Ceph mount; the local [results report](../reports/PARTNER_LOOP_RESULTS.md) stores aggregates and limitations.
