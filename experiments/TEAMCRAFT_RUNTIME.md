# TeamCraft runtime and private RGB channel

The released TeamCraft `BuildEnv` is installed on remote Ceph at
`/home/hjh/interactive-ai-comm/benchmark_sources/teamcraft`. Java, portable
Node 20, Python packages, npm cache, temporary world copies, logs, and output
images all use `/home/hjh/interactive-ai-comm`, a verified Ceph mount. Each
Slurm job checks the mount and node root free space before launching.

The Node dependency tree needed two compatibility fixes. The current
`minecrafthawkeye` exports its plugin as `.default`, so the three TeamCraft
Mineflayer entrypoints use `require("minecrafthawkeye").default`. The
repository's custom `prismarine-viewer/index.js` must replace the npm copy so
that `.render` is available. Node canvas 2.11.2, nested canvas 3.2.3, and
headless-gl 8.1.6 use their matching released Linux x64 binaries. They are
stored on Ceph under `tools/teamcraft-wheels`; the system `libstdc++` must
precede the bundled canvas libraries in `LD_LIBRARY_PATH`.

`teamcraft_smoke.sbatch` starts the official Minecraft server with unique
ports and a user-space Xvfb. `teamcraft_smoke.py` uses `PrivateBuildChannel` to
give each agent its own live RGB camera, inventory and assigned target-view
snapshots. It withholds the global voxel state from policy observations while
keeping it in `BuildEnv` for scoring. The image channel transmits JPEG pixels
and accounts for the actual encoded byte count.

Completed runtime checks on 2026-12-04:

| Build seed | Target blocks | Result | RGB relay |
|---|---:|---|---:|
| 1 | 5 | Reset and one no-op step completed; reward 0 | 48,322 bytes |
| 3 | 12 | Reset and one no-op step completed; reward 0 | 51,465 bytes |

Both agents received 480×640 RGB images. Agent 1 received target views 0 and
2, agent 2 received target view 1, and the recipient received the relayed RGB
image. A separate seed-3 probe then asked bot1 and bot2 to place two blocks at
answer-key coordinates. Both were placed correctly, giving `hits=2`,
`placed=2`, and reward `2/12` in job 42735. This verifies that actions change
the shared world and score; it is an oracle diagnostic excluded from method
performance. These checks establish the environment and channel only. There has
been no learned communication policy, building run, or AdaLoop comparison in
TeamCraft yet. Remote image payloads remain on Ceph in
`benchmark_sources/teamcraft/runtime/output-42730`, `output-42732`, and
`output-42735`.

On the seed-3 target snapshots, a centered 160×160 JPEG at quality 70 costs
5,513–6,788 bytes, compared with 51,465 bytes for the transmitted 640×480
full frame. This is a bandwidth diagnostic. We have not measured whether the
centered crop preserves enough information for a build decision.
