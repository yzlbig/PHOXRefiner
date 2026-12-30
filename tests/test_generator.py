"""Protocol checks on synthetic task IDs, no checkpoints or downloads."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

from phoxrefiner.data.prompts import COMPACT_RULE
from phoxrefiner.generator.records import encode, prepare
from phoxrefiner.generator.sampling import plan_samples, render, write_batches
from phoxrefiner.generator.training import ResponseWeighting


def example(uid="a", split="train"):
    return {
        "meta": {
            "group_id": f"group-{split}",
            "unit_uid": uid,
            "unit_id": "R1+R2",
            "unit_sites": ["R1", "R2"],
            "current_fragment": "[1*]CC[2*]",
            "reference_cuts": [],
            "reference_ligand_smiles": "example",
            "split": split,
            "target_fragment": "withheld",
            "source_candidate_ee": 87,
        },
        "conversations": [
            {"from": "system", "value": "Instructions\n" + COMPACT_RULE},
            {"from": "human", "value": f"Task {split}"},
            {"from": "gpt", "value": "R1: [1*]CCC[2*]"},
        ],
    }


class TokenizerStub:
    bos_token_id = 7
    chat_template = "test"

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return list(text.encode())

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        assert [m["role"] for m in messages] == ["system", "user"]
        return " ".join(m["content"] for m in messages)


class TestGenerator(unittest.TestCase):
    def setUp(self):
        self.train = [example()]
        self.val = [example("b", "val")]
        self.row = {"case_uid": "a", "unit_id": "R1+R2", "fragment": "[1*]C[2*]", "weight": 1.0}

    def test_reflow_retains_original_supervision_and_adds_joint_site_prefix(self):
        zero, _ = prepare(self.train, self.val, None)
        self.assertEqual(zero[0][0][0]["value"], "Instructions")
        self.assertTrue(zero[0][0][2]["value"].startswith("R1: "))
        rows, dev = prepare(
            self.train,
            self.val,
            [
                dict(self.row, weight=0.7),
                dict(self.row, weight=1.3, fragment="[1*]CCCC[2*]"),
            ],
        )
        self.assertEqual([w for _, w in rows], [1, 0.7, 1.3])
        self.assertEqual(dev[0][1], 1)
        self.assertTrue(rows[0][0][0]["value"].endswith(COMPACT_RULE))
        self.assertEqual(rows[1][0][2]["value"], "R1+R2: [1*]C[2*]")

    def test_only_answer_and_end_token_are_supervised(self):
        x = encode(TokenizerStub(), self.train[0]["conversations"], 1.2)
        target = list(b"R1: [1*]CCC[2*]<|eot_id|>")
        self.assertEqual(x["weight"], 1.2)
        self.assertEqual(x["labels"][-len(target) :], target)
        self.assertEqual(x["input_ids"][-len(target) :], target)
        self.assertEqual(set(x["labels"][: -len(target)]), {-100})

    def test_feedback_must_come_from_training_and_be_normalized(self):
        for change in (
            {"case_uid": "b"},
            {"unit_id": "R3"},
            {"weight": 0.5},
            {"weight": float("nan")},
            {"group_id": "group-val"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                prepare(self.train, self.val, [dict(self.row, **change)])
        with self.assertRaises(ValueError):
            prepare(self.train, self.val, [self.row, self.row])
        self.val[0]["meta"]["group_id"] = "group-train"
        with self.assertRaises(ValueError):
            prepare(self.train, self.val, None)

    def test_budget_and_no_target_fields_in_raw(self):
        tasks, unique, extra = plan_samples([example("a"), example("b")], 16, 50, True)
        self.assertEqual((unique, extra), (1, {18: [0]}))
        prompts = [render(TokenizerStub(), t) for t in tasks]
        self.assertEqual(prompts, ["Instructions Task train"] * 2)

        def mock(batch, n):
            return [["R1: [1*]C[2*]"] * n for _ in batch]

        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "raw.jsonl"
            write_batches(path, tasks, prompts, {16: [0, 1]}, 0, mock)
            write_batches(path, tasks, prompts, extra, 16, mock)
            raw = path.read_text(encoding="utf-8")
        self.assertNotIn("target_fragment", raw)
        self.assertNotIn("source_candidate_ee", raw)
        self.assertNotIn("gpt", raw)
        rows = [json.loads(line) for line in raw.splitlines()]
        self.assertEqual(len(rows), 50)
        self.assertEqual(len({(r["case_uid"], r["sample_id"]) for r in rows}), 50)

    def test_test_budget_cannot_include_supplement(self):
        task = example("c", "test")
        task["conversations"].pop()
        for minimum, original in [(50, False), (0, True)]:
            with self.assertRaises(ValueError):
                plan_samples([task], 16, minimum, original)
        tasks, count, extra = plan_samples([task], 16)
        self.assertEqual((count, extra), (1, {}))
        self.assertIn(COMPACT_RULE, render(TokenizerStub(), tasks[0]))

    @unittest.skipUnless(
        all(find_spec(name) for name in ("torch", "transformers", "peft", "accelerate")),
        "requires the generator environment",
    )
    def test_lora_gradient_scaling_and_unweighted_validation(self):
        import peft
        import torch
        import transformers as tf

        class TinyTrainer(ResponseWeighting, tf.Trainer):
            pass

        model = tf.LlamaForCausalLM(
            tf.LlamaConfig(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
            )
        )
        model = peft.get_peft_model(
            model,
            peft.LoraConfig(
                r=2, lora_alpha=2, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"
            ),
        )
        trainer = object.__new__(TinyTrainer)
        trainer.args = SimpleNamespace(past_index=-1, average_tokens_across_devices=True)
        trainer.compute_loss_func = trainer.label_smoother = None
        trainer.model_accepts_loss_kwargs = False
        row = {"input_ids": [3, 5, 7, 9, 12, 19], "labels": [-100, -100, -100, 9, 12, 19]}
        model.train()
        pred = model(**tf.default_data_collator([row]))
        gold = torch.nn.functional.cross_entropy(
            pred.logits[0, 2:-1, :].float(), torch.tensor([9, 12, 19])
        )
        param = next(p for n, p in model.named_parameters() if "v_proj.lora_B" in n)
        grad = torch.autograd.grad(gold, param)[0]
        self.assertGreater(float(grad.norm()), 0.0)
        for w in [0.5, 1.0, 1.5]:
            batch = tf.default_data_collator([dict(row, weight=w)])
            loss = trainer.compute_loss(model, batch)
            torch.testing.assert_close(loss, gold * w)
            torch.testing.assert_close(torch.autograd.grad(loss, param)[0], grad * w)
        model.eval()
        with torch.no_grad():
            loss = trainer.compute_loss(model, tf.default_data_collator([row]))
            torch.testing.assert_close(loss, gold)
