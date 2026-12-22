"""Isolate RGB-clue sender localization under a held-out tile palette."""
import argparse
import json
from pathlib import Path

import torch
import visual_query_64
from train_visual_matcher import VisualTemplateMatcher


def main(a):
    rows = []
    original_palette = visual_query_64.PALETTE
    heldout_palette = torch.tensor([[.25, .65, .65], [.65, .25, .65],
                                    [.65, .50, .25], [.55, .55, .55]])
    for palette_name, palette in [('seen', original_palette), ('heldout', heldout_palette)]:
        visual_query_64.PALETTE = palette
        for noise in a.noises:
            for test_seed in a.test_seeds:
                x, _, q, clue, loc, _, _ = visual_query_64.episodes(
                    a.n, test_seed, a.device, noise)
                for train_seed in a.train_seeds:
                    model = VisualTemplateMatcher().to(a.device)
                    path = Path(a.checkpoints) / f'{train_seed}.pt'
                    model.load_state_dict(torch.load(path, map_location=a.device,
                                                     weights_only=True))
                    model.eval()
                    with torch.no_grad():
                        pred = [model(x, q[:, turn], clue[:, turn]).argmax(-1)
                                for turn in range(3)]
                    acc = [(p == loc[:, turn]).float().mean().item()
                           for turn, p in enumerate(pred)]
                    rows.append(dict(palette=palette_name, noise=noise,
                                     test_seed=test_seed, train_seed=train_seed,
                                     tile_accuracy=sum(acc)/3,
                                     first_tile_accuracy=acc[0],
                                     second_tile_accuracy=(acc[1]+acc[2])/2))
    visual_query_64.PALETTE = original_palette
    Path(a.output).write_text(json.dumps(dict(config=vars(a), rows=rows), indent=2))
    for name in ('seen', 'heldout'):
        for noise in a.noises:
            vals = [r['tile_accuracy'] for r in rows
                    if r['palette']==name and r['noise']==noise]
            print(name, noise, sum(vals)/len(vals), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True)
    p.add_argument('--checkpoints', required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--n', type=int, default=2048)
    p.add_argument('--train-seeds', type=int, nargs='+', default=[101,102,103])
    p.add_argument('--test-seeds', type=int, nargs='+', default=[1712731,1712732,1712733])
    p.add_argument('--noises', type=float, nargs='+', default=[.05,.08])
    main(p.parse_args())
