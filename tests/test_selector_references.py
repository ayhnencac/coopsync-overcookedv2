import itertools,random,unittest
from selector.data import facts_from_scene,symbolic_answers
from selector.references import exact_select,completion_select
from pilot import make_task
class ReferenceTests(unittest.TestCase):
    def test_exact_matches_brute_force(self):
        for seed in range(8):
            scene,qs=make_task(random.Random(seed),4);fs=facts_from_scene(scene);qs=qs[:4]
            for budget in (1,2,4):
                exact=exact_select(fs,qs,budget)
                brute=max(len(symbolic_answers(list(s),qs)) for s in itertools.combinations(fs,budget))
                self.assertEqual(len(symbolic_answers(exact,qs)),brute)
                self.assertLessEqual(len(exact),budget)
                self.assertLessEqual(len(symbolic_answers(completion_select(fs,qs,budget),qs)),brute)
if __name__=='__main__':unittest.main()

class FreshSplitTests(unittest.TestCase):
    def test_rejects_all_prior_splits(self):
        import tempfile,json
        from pathlib import Path
        from selector.data import make_splits
        from selector.prepare_audit import prepare
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);make_splits(root/'old',(10,5,5,3),seed=20261220)
            prepare(root/'old',root/'new',count=20,seed=20261220)
            old={r['scene_hash'] for split in ('train','validation','test','calibration') for r in json.loads((root/'old'/(split+'.json')).read_text())}
            new=json.loads((root/'new/fresh.json').read_text())
            self.assertEqual(len(new),20);self.assertFalse(old & {r['scene_hash'] for r in new})
            self.assertGreater(json.loads((root/'new/manifest.json').read_text())['duplicate_rejections'],0)
