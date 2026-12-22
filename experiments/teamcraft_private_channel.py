"""Private RGB observations and a measured image channel for TeamCraft BuildEnv.

The released BuildEnv returns all cameras and a target voxel state to one caller.
This wrapper gives each policy only its camera, assigned target snapshots, and
inventory. It keeps the target state inside BuildEnv for reward computation.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class ChannelStats:
    messages: int
    bytes_sent: int


class PrivateBuildChannel:
    def __init__(self, env, agents: tuple[str, ...], byte_budget: int,
                 withheld_goal_agents: tuple[str, ...] = ()):
        if len(agents) < 2 or byte_budget <= 0:
            raise ValueError("Need at least two agents and a positive byte budget")
        self.env = env
        self.agents = agents
        self.byte_budget = byte_budget
        if not set(withheld_goal_agents) <= set(agents):
            raise ValueError("Withheld-goal agents must be in the team")
        self.withheld_goal_agents = frozenset(withheld_goal_agents)
        self.images = {}
        self.inbox = {agent: [] for agent in agents}
        self.messages = 0
        self.bytes_sent = 0

    def reset(self, seed: int):
        target_views, result = self.env.reset(seed=seed)
        if tuple(self.env.bot_list) != self.agents:
            raise ValueError("Agent names do not match the scene")
        # The released build task uses bot4 as the movable goal camera. Its
        # first three snapshots are taken before the target is cleared.
        goals = [target_views[view]["bot4"] for view in (0, 1, 2)]
        self.goal_views = {
            agent: {view: goals[view] for view in range(3)
                    if view % len(self.agents) == index
                    and agent not in self.withheld_goal_agents}
            for index, agent in enumerate(self.agents)
        }
        self.inbox = {agent: [] for agent in self.agents}
        self.messages = 0
        self.bytes_sent = 0
        return self._private(result)

    def step(self, actions):
        return self._private(self.env.step(actions))

    def _private(self, result):
        rgb, _global_voxel_state, inventory, done, reward = result
        self.images = {agent: rgb[agent] for agent in self.agents}
        return {
            agent: {
                "rgb": self.images[agent],
                "goal_views": self.goal_views[agent],
                "inventory": inventory[agent],
                "inbox": self.inbox[agent],
                "done": done,
                "reward": reward,
            }
            for agent in self.agents
        }

    def send_image(self, sender: str, recipient: str, image: np.ndarray,
                   box: tuple[int, int, int, int] | None = None,
                   quality: int = 70) -> int:
        """Deliver JPEG pixels only; return the encoded byte count."""
        if sender not in self.agents or recipient not in self.agents or sender == recipient:
            raise ValueError("Sender and recipient must be different agents")
        allowed = [self.images[sender], *self.goal_views[sender].values()]
        if not any(image is source for source in allowed):
            raise ValueError("Sender can transmit only its private RGB images")
        frame = Image.fromarray(image).convert("RGB")
        if box is not None:
            left, top, right, bottom = box
            if not (0 <= left < right <= frame.width and 0 <= top < bottom <= frame.height):
                raise ValueError("Crop box is outside the image")
            frame = frame.crop(box)
        encoded = BytesIO()
        frame.save(encoded, format="JPEG", quality=quality)
        payload = encoded.getvalue()
        if self.bytes_sent + len(payload) > self.byte_budget:
            raise ValueError("Communication byte budget exceeded")
        decoded = np.array(Image.open(BytesIO(payload)).convert("RGB"))
        self.inbox[recipient].append(decoded)
        self.bytes_sent += len(payload)
        self.messages += 1
        return len(payload)

    def stats(self) -> ChannelStats:
        return ChannelStats(self.messages, self.bytes_sent)
