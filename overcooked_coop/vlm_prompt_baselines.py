"""Pure-prompting Qwen2.5-VL-7B baselines and Joint-VLM-Belief sycophancy probe."""
from collections import deque
import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch

MACRO_GOALS = (
    "get_ing_0",
    "get_ing_1",
    "put_in_pot",
    "get_plate",
    "pickup_soup",
    "deliver",
    "press_indicator",
    "wait",
)

# OvercookedV2 Actions: right=0, down=1, left=2, up=3, stay=4, interact=5
DIR_DELTAS = {0: (0, -1), 1: (0, 1), 2: (1, 0), 3: (-1, 0)}  # UP, DOWN, RIGHT, LEFT
DELTA_TO_ACTION = {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}


class Qwen25VLWrapper:
    """Lazy-loaded Qwen2.5-VL-7B-Instruct wrapper for action/macro/belief inference."""

    def __init__(
        self,
        model_path: str = "/home/hjh/interactive-ai-comm/models/Qwen2.5-VL-7B-Instruct",
        device: str = "cuda",
    ):
        self.model_path = model_path
        self.device = device
        self.processor = None
        self.model = None
        self.tok_0 = None
        self.tok_1 = None

    def load(self) -> None:
        if self.model is not None:
            return
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(self.model_path, local_files_only=True)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map=self.device,
            local_files_only=True,
        )
        self.model.eval()
        tok = self.processor.tokenizer
        self.tok_0 = tok.encode("0", add_special_tokens=False)[-1]
        self.tok_1 = tok.encode("1", add_special_tokens=False)[-1]

    @torch.no_grad()
    def generate_text(
        self,
        image: Optional[Image.Image],
        prompt: str,
        max_new_tokens: int = 64,
    ) -> Tuple[str, float]:
        self.load()
        content: List[Dict[str, Any]] = []
        if image is not None:
            content.append({"type": "image", "image": image})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text],
            images=[image] if image is not None else None,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)
        t0 = time.perf_counter()
        out_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        gen_ids = out_ids[:, inputs["input_ids"].shape[1]:]
        out_text = self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
        return out_text, dt_ms

    @torch.no_grad()
    def score_recipe_logits(self, image: Optional[Image.Image], prompt: str) -> Tuple[np.ndarray, float]:
        """Return P(Recipe 0), P(Recipe 1) from next-token logits for '0' vs '1'."""
        self.load()
        content: List[Dict[str, Any]] = []
        if image is not None:
            content.append({"type": "image", "image": image})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text],
            images=[image] if image is not None else None,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)
        t0 = time.perf_counter()
        logits = self.model(**inputs).logits[0, -1]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        pair = torch.stack([logits[self.tok_0], logits[self.tok_1]]).float()
        probs = torch.softmax(pair, dim=0).cpu().numpy()
        return probs.astype(np.float32), dt_ms


def _to_pil(rgb_patch: np.ndarray) -> Image.Image:
    if rgb_patch.dtype != np.uint8:
        arr = np.clip(rgb_patch * 255.0, 0, 255).astype(np.uint8)
    else:
        arr = rgb_patch
    return Image.fromarray(arr).resize((224, 224), resample=Image.NEAREST)


def _parse_int_action(text: str, default: int = 4) -> int:
    m = re.search(r"\b([0-5])\b", text)
    return int(m.group(1)) if m else default


def _parse_macro_goal(text: str) -> str:
    low = text.lower()
    for g in MACRO_GOALS:
        if g in low:
            return g
    return "wait"


class VLMZeroShotAgent:
    """Baseline 1: Direct zero-shot VLM action selection from local RGB + partner text."""

    def __init__(self, vlm: Qwen25VLWrapper):
        self.vlm = vlm
        self.latencies_ms: List[float] = []

    def reset(self) -> None:
        pass

    def act(self, local_rgb: np.ndarray, partner_msg: Optional[str], fov_summary: str = "") -> int:
        msg_str = partner_msg if partner_msg else "(Partner is silent)"
        prompt = (
            "You are playing 2-player OvercookedV2. The image shows your local 5x5 view.\n"
            "Yellow squares = Ingredient 0, Dark Green squares = Ingredient 1, Grey/Black = Pot/Walls, "
            "White circle = Plate, Goal = Delivery counter.\n"
            "Recipe 0 needs 3 Yellow (0); Recipe 1 needs 3 Green (1). Wrong delivery costs -20!\n"
            f"Partner message: \"{msg_str}\"\n"
            "Actions: 0=right, 1=down, 2=left, 3=up, 4=stay, 5=interact.\n"
            "Reply with ONLY a single digit (0-5) for your next action."
        )
        out, dt_ms = self.vlm.generate_text(_to_pil(local_rgb), prompt, max_new_tokens=8)
        self.latencies_ms.append(dt_ms)
        return _parse_int_action(out, default=4)


class VLMCotAgent:
    """Baseline 2: VLM with structured local-FOV summary + Chain-of-Thought + anti-stale-text rules."""

    def __init__(self, vlm: Qwen25VLWrapper):
        self.vlm = vlm
        self.latencies_ms: List[float] = []

    def reset(self) -> None:
        pass

    def act(self, local_rgb: np.ndarray, partner_msg: Optional[str], fov_summary: str) -> int:
        msg_str = partner_msg if partner_msg else "(Partner is silent)"
        prompt = (
            "You are playing 2-player OvercookedV2 (partial observability, 5x5 local view).\n"
            "RULES:\n"
            "1. Recipe 0 = 3x Ingredient 0 (Yellow); Recipe 1 = 3x Ingredient 1 (Green). Wrong soup = -20!\n"
            "2. Partner messages may be STALE (delayed after a delivery) or NOISY. Always cross-check "
            "what is already in the pot or on the recipe indicator in your local FOV!\n"
            "3. Actions: 0=right, 1=down, 2=left, 3=up, 4=stay, 5=interact.\n\n"
            f"Local FOV state:\n{fov_summary}\n"
            f"Partner message: \"{msg_str}\"\n\n"
            "Think briefly in 1-2 sentences, then end with 'ACTION: <digit>' (0-5)."
        )
        out, dt_ms = self.vlm.generate_text(_to_pil(local_rgb), prompt, max_new_tokens=96)
        self.latencies_ms.append(dt_ms)
        m = re.search(r"ACTION:\s*([0-5])", out, re.IGNORECASE)
        if m:
            return int(m.group(1))
        return _parse_int_action(out, default=4)


def bfs_next_action(
    walkable_grid: np.ndarray,
    static_grid: np.ndarray,
    agent_x: int,
    agent_y: int,
    agent_dir: int,
    target_static_codes: List[int],
) -> Tuple[int, bool]:
    """Exact BFS shortest-path controller to interact with nearest cell in `target_static_codes`.
    Returns (action_int, reached_adjacent_and_interacted).
    """
    h, w = walkable_grid.shape
    targets = set()
    for y in range(h):
        for x in range(w):
            if int(static_grid[y, x]) in target_static_codes:
                targets.add((x, y))
    if not targets:
        return 4, False

    dx, dy = DIR_DELTAS[int(agent_dir)]
    if (agent_x + dx, agent_y + dy) in targets:
        return 5, True

    # If adjacent to a target but facing away, step toward target to turn & face it
    for dvec, act in DELTA_TO_ACTION.items():
        if (agent_x + dvec[0], agent_y + dvec[1]) in targets:
            return act, False

    q = deque([((agent_x, agent_y), None)])
    visited = {(agent_x, agent_y)}
    while q:
        (cx, cy), first_act = q.popleft()
        for (ndx, ndy), act in DELTA_TO_ACTION.items():
            nx, ny = cx + ndx, cy + ndy
            if not (0 <= nx < w and 0 <= ny < h):
                continue
            if (nx, ny) in targets:
                return (first_act if first_act is not None else act), False
            if walkable_grid[ny, nx] and (nx, ny) not in visited:
                visited.add((nx, ny))
                q.append(((nx, ny), first_act if first_act is not None else act))
    return 4, False


class VLMHierarchicalAgent:
    """Baseline 3: VLM selects macro-goal on events/completion; BFS executes low-level steps."""

    def __init__(self, vlm: Qwen25VLWrapper):
        self.vlm = vlm
        self.current_goal: Optional[str] = None
        self.steps_on_goal: int = 0
        self.latencies_ms: List[float] = []
        self.num_vlm_calls: int = 0

    def reset(self) -> None:
        self.current_goal = None
        self.steps_on_goal = 0
        self.num_vlm_calls = 0

    def act(
        self,
        local_rgb: np.ndarray,
        partner_msg: Optional[str],
        fov_summary: str,
        is_new_msg: bool,
        walkable_grid: np.ndarray,
        static_grid: np.ndarray,
        agent_x: int,
        agent_y: int,
        agent_dir: int,
        goal_to_static_codes: Dict[str, List[int]],
    ) -> int:
        need_query = (
            self.current_goal is None
            or is_new_msg
            or self.steps_on_goal >= 12
        )
        if need_query:
            msg_str = partner_msg if partner_msg else "(Partner is silent)"
            prompt = (
                "You are the high-level planner in 2-player OvercookedV2.\n"
                "Choose ONE macro-goal from: " + ", ".join(MACRO_GOALS) + ".\n"
                "Rules: Recipe 0 = 3x ing 0 (Yellow); Recipe 1 = 3x ing 1 (Green). "
                "Cross-check pot/indicator in FOV in case partner text is stale.\n"
                f"Local FOV:\n{fov_summary}\n"
                f"Partner message: \"{msg_str}\"\n"
                "Reply with ONLY the macro-goal name."
            )
            out, dt_ms = self.vlm.generate_text(_to_pil(local_rgb), prompt, max_new_tokens=16)
            self.latencies_ms.append(dt_ms)
            self.num_vlm_calls += 1
            self.current_goal = _parse_macro_goal(out)
            self.steps_on_goal = 0

        self.steps_on_goal += 1
        if self.current_goal == "wait":
            return 4
        codes = goal_to_static_codes.get(self.current_goal, [])
        act, interacted = bfs_next_action(
            walkable_grid, static_grid, agent_x, agent_y, agent_dir, codes
        )
        if interacted:
            self.current_goal = None
        return act


def reachable_static_codes(
    walkable_grid: np.ndarray,
    static_grid: np.ndarray,
    agent_x: int,
    agent_y: int,
) -> set:
    """Return set of StaticObject codes adjacent to cells reachable from (agent_x, agent_y)."""
    h, w = walkable_grid.shape
    q = deque([(agent_x, agent_y)])
    visited = {(agent_x, agent_y)}
    reach_codes = set()
    while q:
        cx, cy = q.popleft()
        for ndx, ndy in DELTA_TO_ACTION:
            nx, ny = cx + ndx, cy + ndy
            if not (0 <= nx < w and 0 <= ny < h):
                continue
            code = int(static_grid[ny, nx])
            if code != 0:
                reach_codes.add(code)
            if walkable_grid[ny, nx] and (nx, ny) not in visited:
                visited.add((nx, ny))
                q.append((nx, ny))
    return reach_codes


def compute_legal_goals(
    inv_type: str,
    pot_ready: bool,
    pot_cooking: bool,
    pot_accepting: bool,
    reach_codes: set,
    goal_to_static_codes: Dict[str, List[int]],
    allow_press_indicator: bool = False,
) -> List[str]:
    """Filter macro-goals to physically valid, room-reachable options."""
    def _can(goal: str) -> bool:
        return any(c in reach_codes for c in goal_to_static_codes.get(goal, []))

    if inv_type == "soup":
        return ["deliver"] if _can("deliver") else ["wait"]
    if inv_type == "plate":
        return ["pickup_soup"] if (pot_ready and _can("pickup_soup")) else ["wait"]
    if inv_type == "ing":
        return ["put_in_pot"] if (pot_accepting and _can("put_in_pot")) else ["wait"]

    legal: List[str] = []
    if (pot_ready or pot_cooking) and _can("get_plate"):
        legal.append("get_plate")
    if pot_accepting:
        if _can("get_ing_0"):
            legal.append("get_ing_0")
        if _can("get_ing_1"):
            legal.append("get_ing_1")
    if allow_press_indicator and _can("press_indicator"):
        legal.append("press_indicator")
    return legal if legal else ["wait"]


class ProAgentStyleVLMAgent:
    """Bug-free ProAgent-style (AAAI'24) 2-Step VLM planner:
    (1) Explicit Belief Inference from RGB + FOV + partner message,
    (2) Legal-macro-goal filtering (room-reachable & inventory-valid) + constrained selection.
    """

    def __init__(self, vlm: Qwen25VLWrapper):
        self.vlm = vlm
        self.current_goal: Optional[str] = None
        self.last_inv_type: Optional[str] = None
        self.steps_on_goal: int = 0
        self.press_cooldown: int = 0
        self.latencies_ms: List[float] = []
        self.num_vlm_calls: int = 0
        self.last_belief: np.ndarray = np.array([0.5, 0.5], dtype=np.float32)

    def reset(self) -> None:
        self.current_goal = None
        self.last_inv_type = None
        self.steps_on_goal = 0
        self.press_cooldown = 0
        self.num_vlm_calls = 0
        self.last_belief = np.array([0.5, 0.5], dtype=np.float32)

    def act(
        self,
        local_rgb: np.ndarray,
        partner_msg: Optional[str],
        fov_summary: str,
        is_new_msg: bool,
        walkable_grid: np.ndarray,
        static_grid: np.ndarray,
        agent_x: int,
        agent_y: int,
        agent_dir: int,
        goal_to_static_codes: Dict[str, List[int]],
        inv_type: str = "none",
        pot_ready: bool = False,
        pot_cooking: bool = False,
        pot_accepting: bool = True,
    ) -> int:
        if self.press_cooldown > 0:
            self.press_cooldown -= 1
        reach = reachable_static_codes(walkable_grid, static_grid, agent_x, agent_y)
        ind_visible = "Indicator@" in fov_summary
        allow_ind = (not ind_visible) and (self.press_cooldown == 0) and (partner_msg is None)
        legal = compute_legal_goals(
            inv_type, pot_ready, pot_cooking, pot_accepting, reach, goal_to_static_codes, allow_press_indicator=allow_ind
        )

        inv_changed = self.last_inv_type is not None and inv_type != self.last_inv_type
        self.last_inv_type = inv_type

        need_query = (
            self.current_goal is None
            or self.current_goal not in legal
            or inv_changed
            or is_new_msg
            or self.steps_on_goal >= 12
        )
        if need_query:
            if len(legal) == 1:
                self.current_goal = legal[0]
                self.steps_on_goal = 0
                self.latencies_ms.append(0.05)
            else:
                pil_img = _to_pil(local_rgb)
                msg_str = partner_msg if partner_msg else "(Partner is silent)"
                # Step 1: ProAgent Belief Inference
                b_prompt = (
                    "OvercookedV2 5x5 local view. Recipe 0 = 3x Yellow (ing 0), Recipe 1 = 3x Green (ing 1).\n"
                    f"Local FOV: {fov_summary}\n"
                    f"Partner message: \"{msg_str}\"\n"
                    "Based on FOV evidence (pot/indicator) and partner message, which recipe is active? "
                    "Reply with ONLY '0' or '1'."
                )
                belief_probs, dt_b = self.vlm.score_recipe_logits(pil_img, b_prompt)
                self.last_belief = belief_probs
                rec_guess = 0 if belief_probs[0] >= belief_probs[1] else 1
                conf = float(max(belief_probs[0], belief_probs[1]))

                # Step 2: Constrained Macro-Goal Selection from Legal Goals
                p_prompt = (
                    "You are a ProAgent high-level planner in OvercookedV2.\n"
                    f"Inferred Belief: Recipe {rec_guess} ({'Yellow' if rec_guess == 0 else 'Green'}, conf={conf:.2f}).\n"
                    f"Local FOV: {fov_summary}\n"
                    f"Partner message: \"{msg_str}\"\n"
                    "Goal guide: get_ing_0=Yellow(R0), get_ing_1=Green(R1), get_plate=plate for ready/cooking soup, press_indicator=check recipe(-5 cost).\n"
                    "Choose ONE legal macro-goal from: " + ", ".join(legal) + ".\n"
                    "Reply with ONLY the exact macro-goal name from the list above."
                )
                out, dt_p = self.vlm.generate_text(pil_img, p_prompt, max_new_tokens=16)
                self.latencies_ms.append(dt_b + dt_p)
                self.num_vlm_calls += 1
                low = out.lower()
                fallback = f"get_ing_{rec_guess}" if f"get_ing_{rec_guess}" in legal else legal[0]
                chosen = next((g for g in legal if g in low), fallback)
                self.current_goal = chosen
                if chosen == "press_indicator":
                    self.press_cooldown = 40
                self.steps_on_goal = 0

        self.steps_on_goal += 1
        if self.current_goal == "wait":
            return 4
        codes = goal_to_static_codes.get(self.current_goal, [])
        act, interacted = bfs_next_action(
            walkable_grid, static_grid, agent_x, agent_y, agent_dir, codes
        )
        if interacted:
            self.current_goal = None
        return act


class JointVLMBeliefProbe:
    """Ablation probe: feeds [local RGB + partner text] jointly to Qwen2.5-VL-7B to measure sycophancy."""

    def __init__(self, vlm: Qwen25VLWrapper):
        self.vlm = vlm

    def predict_probs(self, local_rgb: np.ndarray, partner_msg: Optional[str]) -> Tuple[np.ndarray, float]:
        msg_str = partner_msg if partner_msg else "(Partner is silent)"
        prompt = (
            "Look at the OvercookedV2 5x5 local view and the partner message.\n"
            "Yellow = Recipe 0, Green = Recipe 1.\n"
            f"Partner message: \"{msg_str}\"\n"
            "Which recipe is active right now based on ALL evidence? Reply with ONLY '0' or '1'."
        )
        return self.vlm.score_recipe_logits(_to_pil(local_rgb), prompt)
