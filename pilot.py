"""Local task preparation and scoring. No model/network calls or GPU use."""
import argparse
import itertools
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


def truth(scene, q):
    a, b = scene["nodes"][q["a"]], scene["nodes"][q["b"]]
    relation = q["relation"]
    if relation == "left_of":
        return a[0] < b[0]
    if relation == "above":
        return a[1] < b[1]
    if relation == "connected":
        return sorted([q["a"], q["b"]]) in scene["edges"]
    raise ValueError(relation)


def render(scene, path):
    canvas = Image.new("RGB", (640, 640), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=22)
    for i in range(4):
        draw.text((80 + i * 160, 25), str(i), fill="#556070", font=font, anchor="mm")
        draw.text((25, 80 + i * 160), str(i), fill="#556070", font=font, anchor="mm")
    coords = {k: (80 + x * 160, 80 + y * 160) for k, (x, y) in scene["nodes"].items()}
    for a, b in scene["edges"]:
        draw.line([coords[a], coords[b]], fill="#567087", width=4)
    for label, (x, y) in coords.items():
        draw.ellipse((x-24, y-24, x+24, y+24), fill="#e0efff", outline="#143659", width=3)
        draw.text((x, y), label, fill="#102940", font=font, anchor="mm")
    canvas.save(path)


def make_task(rng, n):
    # Neighbour-only edges avoid ambiguous crossings and lines through nodes.
    cells = rng.sample(list(itertools.product(range(4), repeat=2)), n)
    nodes = dict(zip("ABCDEFGHIJKLMNOP", cells))
    edges = []
    for a, b in itertools.combinations(nodes, 2):
        x, y = nodes[a], nodes[b]
        if abs(x[0]-y[0]) + abs(x[1]-y[1]) == 1 and rng.random() < .7:
            edges.append([a, b])
    scene = {"nodes": nodes, "edges": edges}
    queries = []
    for relation in ("left_of", "above", "connected"):
        pairs = itertools.combinations(nodes, 2) if relation == "connected" else itertools.permutations(nodes, 2)
        candidates = [{"a": a, "b": b, "relation": relation} for a, b in pairs]
        # Exactly balanced true/false questions within each relation.
        for value in (True, False):
            pool = [q for q in candidates if truth(scene, q) is value]
            if len(pool) < 2:
                return make_task(rng, n)
            queries.extend(rng.sample(pool, 2))
    rng.shuffle(queries)
    queries = [{"id": f"q{i:02}", **q} for i, q in enumerate(queries)]
    return scene, queries


def generate(root, seed):
    rng = random.Random(seed)
    index = []
    for n in (4, 8, 12):
        for i in range(8):
            task_id = f"n{n:02}_{i:02}"
            folder = root / task_id
            folder.mkdir(parents=True, exist_ok=True)
            scene, queries = make_task(rng, n)
            render(scene, folder / "sender.png")
            write_json(folder / "receiver.json", {
                "instructions": "Answer using only the sender message and these questions. left_of means strictly smaller x; above means strictly smaller y; connected means a direct undirected line between nodes, not an indirect path. Return a JSON object mapping every question id to true or false.",
                "questions": queries,
            })
            # Private evaluator files must NEVER be supplied to either model.
            write_json(folder / "private.json", {
                "scene": scene,
                "answers": {q["id"]: truth(scene, q) for q in queries},
            })
            index.append({"task_id": task_id, "nodes": n, "questions": len(queries)})
    write_json(root / "index.json", {"schema_version": 2, "seed": seed, "tasks": index})
    return index


def score(expected, predicted):
    # Missing answers, non-booleans and malformed output are incorrect.
    correct = sum(type(predicted.get(k)) is bool and predicted[k] == v for k, v in expected.items())
    return {"correct": correct, "total": len(expected), "accuracy": correct / len(expected),
            "invalid_or_missing": sum(type(predicted.get(k)) is not bool for k in expected),
            "extra_keys": sorted(set(predicted) - set(expected))}


def selfcheck(root):
    tasks = json.loads((root / "index.json").read_text())["tasks"]
    total = 0
    for task in tasks:
        folder = root / task["task_id"]
        private = json.loads((folder / "private.json").read_text())
        queries = json.loads((folder / "receiver.json").read_text())["questions"]
        expected = private["answers"]
        assert sum(expected.values()) * 2 == len(expected)
        assert score(expected, expected)["accuracy"] == 1
        assert score(expected, {k: not v for k, v in expected.items()})["accuracy"] == 0
        assert score(expected, {})["accuracy"] == 0
        assert score(expected, {k: int(v) for k, v in expected.items()})["accuracy"] == 0
        assert score(expected, dict.fromkeys(expected, True))["accuracy"] == .5
        assert all(truth(private["scene"], q) == expected[q["id"]] for q in queries)
        total += len(expected)
    return {"status": "passed", "tasks": len(tasks), "questions": total,
            "always_true_accuracy": .5, "model_inference_run": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["generate", "selfcheck", "score"])
    parser.add_argument("--root", type=Path, default=Path("outputs/pilot"))
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--task")
    parser.add_argument("--prediction", type=Path)
    args = parser.parse_args()
    if args.action == "generate":
        result = {"tasks_generated": len(generate(args.root, args.seed))}
    elif args.action == "selfcheck":
        result = selfcheck(args.root)
        write_json(args.root / "selfcheck.json", result)
    else:
        if not args.task or not args.prediction:
            parser.error("score requires --task and --prediction")
        expected = json.loads((args.root / args.task / "private.json").read_text())["answers"]
        try:
            predicted = json.loads(args.prediction.read_text())
            if not isinstance(predicted, dict):
                predicted = {}
        except json.JSONDecodeError:
            predicted = {}
        result = score(expected, predicted)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
