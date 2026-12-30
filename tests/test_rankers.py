"""Small directed comparison examples. No paper predictions or weights required."""

import math
import random
import unittest
from importlib.util import find_spec

from phoxrefiner.rankers import sampling
from phoxrefiner.rankers.context import build_context_text, context_sample
from phoxrefiner.rankers.protocol import audit, metrics, partition


def edge(ref, cand):
    smiles = {"a": "C", "b": "CC", "c": "CCC", "d": "CO", "e": "CCO"}
    measured = {"a": 20, "b": 30, "c": 50, "d": 80, "e": 90}
    return {
        "group_id": "g",
        "context": {"temperature_c": 20, "metal_loading": "5/10"},
        "pair_uid": ref + cand,
        "label": 1,
        "ref_point_uid": ref,
        "cand_point_uid": cand,
        "ref_ligand_smiles": smiles[ref],
        "cand_ligand_smiles": smiles[cand],
        "ee_ref": measured[ref],
        "ee_cand": measured[cand],
        "delta_ee": measured[cand] - measured[ref],
    }


class RankingTests(unittest.TestCase):
    def test_context_excludes_label_and_ligand(self):
        fields = edge("a", "b")["context"]
        text = build_context_text(context_sample(fields))
        self.assertIn("metal_eq__0.05", text)
        self.assertIn("ligand_eq__0.1", text)
        self.assertEqual(
            text, build_context_text(context_sample(dict(fields, ligand_smiles="CCS", ee=91)))
        )

    def test_only_observed_edges_contribute(self):
        rows = [edge("a", "d"), edge("b", "e"), edge("a", "b")]
        groups, _, metadata = sampling.prepare(rows)
        self.assertEqual(metadata["unique_allowed_edges"], 2)
        _, pos, neg, mask = sampling.draw_masked(groups, random.Random(7))
        self.assertEqual(set(pos), {"d", "e"})
        self.assertEqual(
            {(p, n) for i, p in enumerate(pos) for j, n in enumerate(neg) if mask[i][j]},
            {("d", "a"), ("e", "b")},
        )
        # No ligand reaches 80. Exactly the best observation becomes positive.
        fallback, _ = sampling.build_groups([edge("a", "b"), edge("b", "c")])
        self.assertEqual(fallback[0]["positive"], ["c"])

    def test_short_tail_weights_and_repeatable_draws(self):
        prepared = sampling.prepare([edge("a", "d"), edge("b", "e")])
        for size, expected in [(64, 32), (14, 8), (52, 26), (17, 9)]:
            x, y = [sampling.Sampler(prepared, 42, 1) for _ in range(2)]
            draws = x.draw(size)
            self.assertEqual(draws, y.draw(size))
            self.assertEqual(len(draws), expected)
            self.assertEqual(sum(item[-1] for item in draws), size)

    def test_crossfit_exhausts_only_the_supplied_training_records(self):
        train = [{"pair_uid": str(i)} for i in range(12)]
        assigned = []
        for fold in [1, 2, 3]:
            seen, heldout = partition(train, fold)
            self.assertEqual((seen, heldout), partition(train[::-1], fold))
            self.assertFalse(any(row in seen for row in heldout))
            self.assertEqual(len(seen), 8)
            assigned.extend(heldout)
        self.assertCountEqual(train, assigned)

    def test_strict_ties_and_macro(self):
        rows = [
            {"pair_uid": str(i), "group_id": g, "logit": z}
            for i, (g, z) in enumerate([("a", 1), ("a", 0), ("b", -1)])
        ]
        results = metrics(rows)
        self.assertEqual(results["ties"], 1)
        self.assertAlmostEqual(results["pair_strict_accuracy"], 1 / 3)
        self.assertAlmostEqual(results["group_mean_strict_accuracy"], 0.25)
        self.assertTrue(math.isfinite(results["bce"]))
        with self.assertRaises(ValueError):
            metrics(rows + [rows[0]])

    @unittest.skipUnless(find_spec("rdkit"), "Requires RDKit")
    def test_leakage_checks(self):
        train = [edge("a", "b")]
        val = [dict(edge("a", "d"), heldout_key="CO", heldout_side="cand")]
        audit(train, val)
        with self.assertRaises(ValueError):
            audit(train, val, [dict(edge("b", "d"), heldout_key="CO", heldout_side="cand")])
        duplicate = dict(
            edge("a", "b"),
            pair_uid="new",
            ref_point_uid="x",
            cand_point_uid="y",
            cand_ligand_smiles="C",
            ref_ligand_smiles="CC",
        )
        with self.assertRaises(ValueError):
            audit(train, [duplicate])


@unittest.skipUnless(find_spec("torch"), "Requires the optional ranker environment")
class LossTests(unittest.TestCase):
    def test_masked_loss_gradients(self):
        import torch

        from phoxrefiner.rankers.auxiliary import aggregate

        scores = torch.zeros((2, 8), requires_grad=True)
        mask = torch.zeros((2, 4, 4), dtype=torch.bool)
        mask[0, 0, :2] = True
        for mode, denom in [("pair", 2), ("multi", 3)]:
            loss = aggregate(scores, mask, torch.ones(2), mode)
            self.assertAlmostEqual(loss.item(), 0.5 * math.log(denom), places=6)
            grad = torch.autograd.grad(loss, scores)[0]
            self.assertTrue(torch.isfinite(grad).all())
            self.assertFalse(grad[1].any())
            self.assertFalse(grad[0, 6:].any())

    @unittest.skipUnless(
        find_spec("transformers") and find_spec("rdkit"), "Requires transformers + RDKit"
    )
    def test_train_and_validation_use_distinct_hinges(self):
        import torch

        from phoxrefiner.rankers.pair import pair_loss

        out = {
            "rank_logit": torch.tensor([0.0]),
            "score_reference": torch.tensor([0.0]),
            "score_candidate": torch.tensor([0.2]),
            "h_candidate": torch.tensor([[0.0]]),
            "h_reference": torch.tensor([[1.0]]),
            "h_context": torch.tensor([[0.2]]),
        }
        train, val, _ = pair_loss(out, torch.tensor([10.0]))
        self.assertAlmostEqual(train.item(), 0.5 * math.log(2) + 0.05 * 0.3, places=6)
        self.assertAlmostEqual(val.item(), math.log(2), places=6)


@unittest.skipUnless(
    all(find_spec(package) for package in ("rdkit", "sklearn", "scipy", "numpy")),
    "Requires the optional CPU baseline environment",
)
class ClassicTests(unittest.TestCase):
    def test_reverse_comparison_and_unknown_conditions(self):
        import numpy as np

        from phoxrefiner.rankers.classic import evaluate, matrices

        train = [edge("a", "b"), edge("b", "c")]
        for row in train:
            row["context"].update(
                substrate1_smiles="C",
                substrate2_smiles=None,
                product_smiles="CC",
                metal_precursor=None,
                solvent="A",
            )
        test = [dict(train[0], context=dict(train[0]["context"], solvent="unseen"))]
        xs = matrices({"train": train, "test": test})
        self.assertEqual(xs["train"]["LR"].shape[1], xs["test"]["LR"].shape[1])
        self.assertEqual((xs["train"]["LR"][:2] + xs["train"]["LR"][2:]).nnz, 0)

        class Fixed:
            def predict_proba(self, matrix):
                return np.array([[0.1, 0.9], [0.7, 0.3]])

        stats, preds = evaluate(Fixed(), xs["test"]["LR"], test)
        self.assertAlmostEqual(preds[0]["preference"], 0.8)
        self.assertEqual(stats["pair_strict_accuracy"], 1.0)
