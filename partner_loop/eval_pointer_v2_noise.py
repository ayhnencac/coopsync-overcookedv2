"""Evaluate fixed v2 checkpoints under stronger RGB rendering noise."""
import argparse
import json
from pathlib import Path

import torch

from train_visual_pointer_structured_v2 import PointerSender
from train_visual_pointer_recurrent import PointerRecurrentSender
from visual_pointer_payload_v2 import episodes
from visual_pointer_payload_eval import evaluate


def main(a):
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for noise in a.noises:
        for test_seed in a.test_seeds:
            x, tray, q, d, _, _, dest, y, _ = episodes(a.test_n, test_seed, a.device, noise)
            idx = torch.arange(len(x), device=x.device)

            def oracle(xx, qq, dd):
                node = (q - qq[:, None]).square().flatten(2).sum(-1).argmin(-1)
                return dest[idx, node]

            with torch.no_grad():
                ceiling = evaluate(oracle, x, tray, q, d, y)['accuracy']
                for model_kind, folder, seeds in (
                    ('structured', a.structured, (241, 242, 243)),
                    ('recurrent', a.recurrent, (251, 252, 253)),
                ):
                    for seed in seeds:
                        m = (PointerSender() if model_kind == 'structured' else
                             PointerRecurrentSender()).to(a.device)
                        m.load_state_dict(torch.load(Path(folder) / f'{seed}.pt',
                                                     map_location=a.device, weights_only=True))
                        m.eval()
                        if model_kind == 'structured':
                            sender = lambda xx, qq, dd: m(xx, qq, dd).argmax(-1)
                        else:
                            sender = lambda xx, qq, dd: m(xx, qq, dd)[:, 0].argmax(-1)
                        accuracy = evaluate(sender, x, tray, q, d, y)['accuracy']
                        rows.append(dict(noise=noise, test_seed=test_seed,
                                         model=model_kind, seed=seed, accuracy=accuracy,
                                         oracle=ceiling))
        print('completed noise', noise, flush=True)
        (out / 'results.json').write_text(json.dumps(dict(config=vars(a), rows=rows), indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True)
    p.add_argument('--structured', required=True)
    p.add_argument('--recurrent', required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--noises', type=float, nargs='+', default=[.05, .08, .12, .16, .20])
    p.add_argument('--test-seeds', type=int, nargs='+', default=[18112731, 18112732, 18112733])
    p.add_argument('--test-n', type=int, default=1024)
    main(p.parse_args())
