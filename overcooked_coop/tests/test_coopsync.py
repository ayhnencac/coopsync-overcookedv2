"""Unit tests for CoopSync communication, conformal gating, trust adaptation, and BFS."""
import unittest
import zlib

import numpy as np

from overcooked_coop.multimodal_comm import (
    AMBIGUOUS_PHRASES,
    RECIPE_0_PHRASES,
    RECIPE_1_PHRASES,
    REGIMES,
    CoopSyncBeliefModule,
    PartnerCommChannel,
    js_divergence,
)

try:
    import torch
    from overcooked_coop.multimodal_comm import LanguageIntentEncoder
    from overcooked_coop.vlm_prompt_baselines import bfs_next_action

    HAS_TORCH = True
except ImportError:
    torch = None
    LanguageIntentEncoder = None
    bfs_next_action = None
    HAS_TORCH = False


class TestPartnerCommChannel(unittest.TestCase):
    def test_all_regimes_and_silent(self):
        self.assertEqual(len(REGIMES), 5)
        ch_sil = PartnerCommChannel("Heldout-Silent", seed=0)
        msg, is_new = ch_sil.step(true_recipe=0, step_idx=0)
        self.assertIsNone(msg)
        self.assertFalse(is_new)
        # Clarification query on Heldout-Silent still returns None
        self.assertIsNone(ch_sil.respond_to_query(true_recipe=0))

        ch_hon = PartnerCommChannel("Heldout-Honest", seed=1)
        msg0, new0 = ch_hon.step(true_recipe=0, step_idx=0)
        self.assertTrue(new0)
        self.assertIn(msg0, RECIPE_0_PHRASES)
        # Query returns honest recipe phrase
        q_resp = ch_hon.respond_to_query(true_recipe=1)
        self.assertIn(q_resp, RECIPE_1_PHRASES)

    def test_stale_delay_and_noisy_pool(self):
        ch_stale = PartnerCommChannel("Heldout-Stale", seed=2, stale_delay=3)
        msg0, new0 = ch_stale.step(true_recipe=0, step_idx=0)
        self.assertTrue(new0)
        self.assertIn(msg0, RECIPE_0_PHRASES)

        # Flip recipe -> delayed for 3 steps
        msg1, new1 = ch_stale.step(true_recipe=1, step_idx=1)
        self.assertFalse(new1)
        self.assertEqual(msg1, msg0)

        for t in (2, 3):
            m, n = ch_stale.step(true_recipe=1, step_idx=t)
            self.assertFalse(n)
            self.assertEqual(m, msg0)

        m_ready, n_ready = ch_stale.step(true_recipe=1, step_idx=4)
        self.assertTrue(n_ready)
        self.assertIn(m_ready, RECIPE_1_PHRASES)

        ch_noisy = PartnerCommChannel("Heldout-Noisy", seed=3)
        valid_pool = set(RECIPE_0_PHRASES) | set(RECIPE_1_PHRASES) | set(AMBIGUOUS_PHRASES)
        for t in range(10):
            m, _ = ch_noisy.step(true_recipe=0, step_idx=t)
            self.assertIn(m, valid_pool)


class TestCoopSyncBeliefModule(unittest.TestCase):
    def test_conformal_gate_and_conflict_flag(self):
        mod = CoopSyncBeliefModule(conformal_q=0.35, conflict_tau=0.15, eta=0.5, query_cooldown=10)
        # Strong agreement -> singleton conformal set, low JS -> no query, unc_flag=0
        b_agree = np.array([0.95, 0.05], dtype=np.float32)
        vec, d_js, should_q = mod.fuse(b_agree, b_agree, has_lang=True)
        self.assertLess(d_js, 1e-4)
        self.assertFalse(should_q)
        self.assertEqual(float(vec[2]), 0.0)
        self.assertGreater(float(vec[0]), 0.9)

        # Strong disagreement -> high JS -> unc_flag=1 and should_query=True
        b_v = np.array([0.95, 0.05], dtype=np.float32)
        b_l = np.array([0.05, 0.95], dtype=np.float32)
        vec_c, d_js_c, should_q_c = mod.fuse(b_v, b_l, has_lang=True)
        self.assertGreater(d_js_c, 0.15)
        self.assertTrue(should_q_c)
        self.assertEqual(float(vec_c[2]), 1.0)
        self.assertEqual(mod.num_queries, 1)

        # Immediate next step is within cooldown -> should_query=False
        _, _, should_q_cool = mod.fuse(b_v, b_l, has_lang=True)
        self.assertFalse(should_q_cool)

    def test_online_mw_trust_update(self):
        mod = CoopSyncBeliefModule(eta=0.5)
        self.assertAlmostEqual(mod.w_v, 0.5)
        self.assertAlmostEqual(mod.w_l, 0.5)
        # Vision right (0.9 on recipe 0), language wrong (0.1 on recipe 0) -> w_v increases
        mod.update_trust(
            b_v=np.array([0.9, 0.1], dtype=np.float32),
            b_l=np.array([0.1, 0.9], dtype=np.float32),
            evidence_recipe=0,
            has_lang=True,
        )
        self.assertGreater(mod.w_v, 0.5)
        self.assertAlmostEqual(mod.w_v + mod.w_l, 1.0, places=6)

    def test_js_divergence_bounds(self):
        p = np.array([0.8, 0.2], dtype=np.float32)
        self.assertAlmostEqual(js_divergence(p, p), 0.0, places=5)
        d = js_divergence(np.array([0.99, 0.01]), np.array([0.01, 0.99]))
        self.assertGreater(d, 0.5)
        self.assertLessEqual(d, np.log(2.0) + 1e-4)


class TestCRC32DeterminismAndTorchModules(unittest.TestCase):
    def test_crc32_hashing_determinism(self):
        bucket_a = zlib.crc32(b"yellow_soup") % 1024
        bucket_b = zlib.crc32(b"yellow_soup") % 1024
        self.assertEqual(bucket_a, bucket_b)

    @unittest.skipUnless(HAS_TORCH, "torch not installed in local env")
    def test_language_intent_encoder_featurize(self):
        enc = LanguageIntentEncoder(num_buckets=1024, num_recipes=2)
        f1 = enc.featurize("Recipe 0 yellow onions!")
        f2 = enc.featurize("Recipe 0 yellow onions!")
        self.assertTrue(torch.allclose(f1, f2))
        self.assertAlmostEqual(float(f1.norm().item()), 1.0, places=5)

    @unittest.skipUnless(HAS_TORCH, "torch not installed in local env")
    def test_bfs_next_action(self):
        # 5x5 grid with walls on border, agent at (1, 2) facing right (0), target at (3, 2)
        walkable = np.zeros((5, 5), dtype=bool)
        walkable[1:4, 1:4] = True
        static = np.zeros((5, 5), dtype=np.int32)
        static[2, 3] = 99
        walkable[2, 3] = False  # target is non-walkable counter/pot

        # From (1, 2) facing right (dir=2 -> (1, 0)) -> step right (action 0) to (2, 2)
        act1, interacted1 = bfs_next_action(walkable, static, 1, 2, 2, [99])
        self.assertEqual(act1, 0)
        self.assertFalse(interacted1)

        # From (2, 2) facing right (dir=2 -> (1, 0)) -> adjacent and facing target -> interact (5)
        act2, interacted2 = bfs_next_action(walkable, static, 2, 2, 2, [99])
        self.assertEqual(act2, 5)
        self.assertTrue(interacted2)


if __name__ == "__main__":
    unittest.main()
