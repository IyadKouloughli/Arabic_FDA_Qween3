"""Comprehensive offline test suite for Arabic_FDA_Qween3 (unittest & pytest compatible)."""

import ast
import json
import os
import pathlib
import sys
import tempfile
import unittest

import torch
import torch.nn as nn
import transformers

PROJECT_DIR = pathlib.Path(__file__).resolve().parent.parent
WORKSPACE_DIR = PROJECT_DIR.parent
SCRIPTS_DIR = PROJECT_DIR / "scripts"
for p in (str(PROJECT_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from _common import build_offline_tiny_qwen
from fda_qwen import (
    ByteOffsetCorpus,
    FDACollator,
    MixedArabicDataset,
    QwenFDA,
    check_real_model,
    compute_der_wer,
    diacritize_causal,
    diacritize_long_text,
    eval_perplexity,
    factorize,
    generate_diacritized,
    get_pad_id,
    get_sep_id,
    load_fda_checkpoint,
    run_preflight_checks,
    save_fda_checkpoint,
)
from fda_qwen.inference import _infer_autocast_ctx, _sample_next_token


class TestArabicFDAQwen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok, base_lm = build_offline_tiny_qwen()
        cls.base_cfg = base_lm.config
        cls.model = QwenFDA(lm=base_lm, dtype=torch.float32, lm_chunk_size=4)
        cls.model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def test_01_preflight_real_eval_corpora_and_no_tok(self):
        run_preflight_checks(None)
        eval_dir = WORKSPACE_DIR / "unified_eval_datasets"
        if not eval_dir.is_dir():
            eval_dir = PROJECT_DIR / "data" / "eval_datasets"
        hadith = (eval_dir / "hadith_gold.txt").read_text(encoding="utf-8").splitlines()
        tash = (eval_dir / "tashkeela_gold.txt").read_text(encoding="utf-8").splitlines()
        run_preflight_checks(self.tok, texts=hadith + tash)

    def test_02_check_real_model_and_degenerate_sep_detection(self):
        from transformers import Qwen2ForCausalLM

        fresh = QwenFDA(lm=Qwen2ForCausalLM(self.base_cfg), dtype=torch.float32, lm_chunk_size=4)
        check_real_model(fresh, self.tok)
        with torch.no_grad():
            sep_id = get_sep_id(self.tok)
            saved = fresh.lm.get_input_embeddings().weight[sep_id].clone()
            fresh.lm.get_input_embeddings().weight[sep_id].zero_()
            try:
                with self.assertRaises(AssertionError):
                    check_real_model(fresh, self.tok)
            finally:
                fresh.lm.get_input_embeddings().weight[sep_id].copy_(saved)

    def test_03_unit_scale_context_and_autocast_helper(self):
        std_tok = self.model._tok_feat(torch.randn(2, 4, self.base_cfg.hidden_size) * 0.02).std(dim=-1)
        self.assertTrue(torch.allclose(std_tok, torch.ones_like(std_tok), atol=0.05))

        class _MockQCfg:
            bnb_4bit_compute_dtype = torch.float16

        self.model.lm.config.quantization_config = _MockQCfg()
        try:
            ctx = _infer_autocast_ctx(self.model, torch.device("cuda", 0))
            self.assertIsInstance(ctx, torch.amp.autocast)
        finally:
            delattr(self.model.lm.config, "quantization_config")

    def test_04_lm_head_dtype_cast_sampling_and_bos_zero(self):
        self.model.eval()
        orig_head = self.model.lm.lm_head
        fp64_head = nn.Linear(self.base_cfg.hidden_size, self.base_cfg.vocab_size, bias=False).to(torch.float64)
        with torch.no_grad():
            fp64_head.weight.copy_(orig_head.weight.detach().to(torch.float64))
        self.model.lm.lm_head = fp64_head
        orig_bos = self.model.lm.config.bos_token_id
        self.model.lm.config.bos_token_id = 0
        try:
            g1 = generate_diacritized(self.model, self.tok, "كتب ", max_new_tokens=4, temperature=0.8, top_p=0.9)
            g2 = generate_diacritized(self.model, self.tok, "", max_new_tokens=2)
            self.assertIsInstance(g1, str)
            self.assertGreaterEqual(len(g1), len("كتب "))
            self.assertIsInstance(g2, str)
            logits = torch.tensor([[1.0, 5.0, 2.0, -10.0]])
            self.assertEqual(_sample_next_token(logits, temperature=0.0), 1)
            self.assertIn(_sample_next_token(logits, temperature=0.7, top_p=0.5), (1, 2))
        finally:
            self.model.lm.config.bos_token_id = orig_bos
            self.model.lm.lm_head = orig_head

    def test_05_load_in_4bit_dtype_and_device_map_forwarding(self):
        from unittest import mock
        from transformers import Qwen2ForCausalLM

        captured = {}

        class _MockBnb:
            def __init__(self, **kw):
                self.kw = kw

        def _mock_from_pretrained(name, **kwargs):
            captured.update(kwargs)
            return Qwen2ForCausalLM(self.base_cfg)

        with (
            mock.patch.object(transformers.AutoModelForCausalLM, "from_pretrained", side_effect=_mock_from_pretrained),
            mock.patch.object(transformers, "BitsAndBytesConfig", _MockBnb),
        ):
            _ = QwenFDA(name="Qwen/Qwen3-4B-Base", dtype=torch.bfloat16, load_in_4bit=True)

        has_dt = captured.get("dtype") == torch.bfloat16 or captured.get("torch_dtype") == torch.bfloat16
        self.assertTrue(has_dt)
        self.assertIn("quantization_config", captured)
        self.assertIn("device_map", captured)

    def test_06_streaming_corpus_mixed_schedule_and_prefix_collator(self):
        with tempfile.TemporaryDirectory() as tmp:
            diac_p = os.path.join(tmp, "diac.txt")
            plain_p = os.path.join(tmp, "plain.txt")
            with open(diac_p, "w", encoding="utf-8") as f:
                for _ in range(15):
                    f.write("كَتَبَ الْوَلَدُ كِتَابًا، ١٢.\n\n")
            with open(plain_p, "w", encoding="utf-8") as f:
                for _ in range(15):
                    f.write("كتب الولد كتابا\n")

            dc = ByteOffsetCorpus(diac_p)
            pc = ByteOffsetCorpus(plain_p)
            try:
                self.assertEqual(len(dc), 15)
                self.assertEqual(len(pc), 15)
                # Reload cached .idx file
                dc2 = ByteOffsetCorpus(diac_p)
                self.assertEqual(len(dc2), 15)
                self.assertEqual(dc2[0], "كَتَبَ الْوَلَدُ كِتَابًا، ١٢.")
                dc2.close()

                ds = MixedArabicDataset(dc, pc, plain_ratio=0.4, batch_size=4, seed=7)
                # Every batch window of 4 must contain at least one diacritized (plain=False) entry
                for start in range(0, len(ds) - 3, 4):
                    flags = [ds[i][1] for i in range(start, start + 4)]
                    self.assertTrue(any(not fl for fl in flags), f"All-plain micro-batch at {start}: {flags}")

                col_causal = FDACollator(self.tok, max_seq_len=12, prefix_mode=False)
                b_c = col_causal([ds[i] for i in range(4)])
                self.assertLessEqual(b_c["input_ids"].shape[1], 12)
                self.assertTrue((b_c["diac_labels"] != -100).any())

                col_pref = FDACollator(self.tok, max_seq_len=24, prefix_mode=True)
                b_p = col_pref([("كَتَبَ الْوَلَدُ كِتَابًا", False), ("كتب الولد", True)])
                self.assertLessEqual(b_p["input_ids"].shape[1], 24)
                self.assertIn("lm_labels", b_p)
            finally:
                dc.close()
                pc.close()

    def test_07_long_text_surface_integrity_and_checkpoint_roundtrip(self):
        from transformers import Qwen2ForCausalLM

        long_gold = " ".join(["كَتَبَ الْوَلَدُ كِتَابًا،"] * 45)
        long_gold = long_gold.replace("، ", "،  ", 2)  # double spaces must not break surface parity
        pred = diacritize_long_text(self.model, self.tok, factorize(long_gold)[0], max_chunk_tokens=18)
        m = compute_der_wer([(long_gold, pred)])
        self.assertGreater(m["chars"], 0)

        ppl_res = eval_perplexity(self.model, self.tok, ["كتب الولد كتابا", "ضرب الرجل"], batch_size=2)
        self.assertGreater(ppl_res["ppl"], 1.0)
        self.assertGreater(ppl_res["tokens"], 0)

        with tempfile.TemporaryDirectory() as ckpt:
            m1 = QwenFDA(lm=Qwen2ForCausalLM(self.base_cfg), dtype=torch.float32)
            with torch.no_grad():
                m1.fda.mlp[2].weight.fill_(0.01)
                m1.layer_weights.fill_(0.2)
            save_fda_checkpoint(m1, ckpt, meta={"stage": "stage1", "step": 5}, trainer_state={"step": 5})

            m2 = QwenFDA(lm=Qwen2ForCausalLM(m1.lm.config), dtype=torch.float32)
            # Load exact same base LM weights so outputs match 1:1
            m2.lm.load_state_dict(m1.lm.state_dict())
            meta = load_fda_checkpoint(m2, ckpt, is_trainable=False)
            self.assertEqual(meta["step"], 5)
            p1 = diacritize_causal(m1, self.tok, "كَتَبَ الْوَلَدُ")
            p2 = diacritize_causal(m2, self.tok, "كَتَبَ الْوَلَدُ")
            self.assertEqual(p1, p2)

    def test_08_code_ast_notebook_and_protected_folder(self):
        for py_file in list((PROJECT_DIR / "fda_qwen").glob("*.py")) + list((PROJECT_DIR / "scripts").glob("*.py")):
            ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

        nb = json.loads((PROJECT_DIR / "Qwen3_4B_FDA_Colab_T4.ipynb").read_text(encoding="utf-8"))
        self.assertGreaterEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 5)
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                py_lines = []
                in_shell = False
                src_text = "".join(cell["source"])
                for ln in src_text.splitlines(keepends=True):
                    stripped = ln.lstrip()
                    if stripped.startswith("!"):
                        in_shell = stripped.rstrip().endswith("\\")
                        continue
                    if in_shell:
                        in_shell = stripped.rstrip().endswith("\\")
                        continue
                    py_lines.append(ln)
                ast.parse("".join(py_lines), filename="notebook_cell.py")

        spec_dir = PROJECT_DIR / "Decoder_Based_Model"
        if spec_dir.is_dir():
            actual_names = sorted(p.name for p in spec_dir.iterdir())
            expected_names = sorted([
                "FDA Decoder SLM Plan for the Arabic Model.md",
                "FDA on Pretrained Qwen Implementation Specification (1).md",
                "FDA_on_Pretrained_Qwen_Implementation_Specification_v2.md",
                "FDA_on_Pretrained_Qwen_Implementation_Specification_v3.md",
            ])
            self.assertEqual(actual_names, expected_names)

        # Verify strict Arabic hygiene (no digits, no foreign letters) on curated data/ if present
        data_dir = PROJECT_DIR / "data"
        if (data_dir / "train_diac.txt").is_file() and (data_dir / "train_plain.txt").is_file():
            import unicodedata as _ud
            from fda_qwen.constants import CHAR2ID as _C2I, is_mark as _im

            allowed_p = set(".,;:!?'\"()[]{}«»؟؛، ")
            for fname in ("train_diac.txt", "val_diac.txt", "train_plain.txt"):
                with open(data_dir / fname, "r", encoding="utf-8") as df:
                    for idx, ln in enumerate(df):
                        if idx >= 1000:
                            break
                        for ch in ln.rstrip("\r\n"):
                            self.assertFalse(_ud.category(ch).startswith("N"), f"Digit {ch!r} in {fname}")
                            self.assertTrue(
                                (ch in _C2I) or _im(ch) or (ch in allowed_p),
                                f"Disallowed foreign/symbol char {ch!r} in {fname}",
                            )

    def test_09_train_resume_preserves_best_der_batches_and_auto_resume(self):
        import subprocess

        train_script = str(SCRIPTS_DIR / "train.py")
        with tempfile.TemporaryDirectory() as tmp:
            diac_p = os.path.join(tmp, "diac.txt")
            val_p = os.path.join(tmp, "val.txt")
            plain_p = os.path.join(tmp, "plain.txt")
            lines = [
                "كَتَبَ الْوَلَدُ كِتَابًا جَمِيلًا\n",
                "قَرَأَ الطَّالِبُ الدَّرْسَ صَبَاحًا\n",
                "ذَهَبَ مُحَمَّدٌ إِلَى الْمَسْجِدِ\n",
                "حَدَّثَنَا عَبْدُ اللَّهِ عَنْ أَبِيهِ\n",
            ]
            with open(diac_p, "w", encoding="utf-8") as f:
                f.writelines(lines * 5)
            with open(val_p, "w", encoding="utf-8") as f:
                f.writelines(lines)
            with open(plain_p, "w", encoding="utf-8") as f:
                f.writelines(["كتب الولد كتابا\n"] * 10)
            out_dir = os.path.join(tmp, "ckpts")

            common = [
                sys.executable, train_script,
                "--offline_tiny", "--skip_preflight",
                "--diac_train", diac_p, "--diac_val", val_p, "--plain_train", plain_p,
                "--batch_size", "2", "--grad_accum", "1", "--max_seq_len", "32",
                "--log_every", "1", "--eval_every", "2", "--save_every", "2",
                "--output_dir", out_dir,
            ]
            # 1. Run Stage 1 (2 steps -> creates stage1_best & stage1_latest)
            subprocess.run(common + ["--stage", "stage1", "--stage1_steps", "2"], check=True)
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "stage1_best", "fda_weights.pt")))

            # 2. Run Stage 2 for 2 steps from stage1_best
            subprocess.run(
                common + ["--stage", "stage2", "--stage2_steps", "2", "--resume", os.path.join(out_dir, "stage1_best")],
                check=True,
            )
            s2_best_meta_path = os.path.join(out_dir, "stage2_best", "meta.json")
            s2_latest_tstate = os.path.join(out_dir, "stage2_latest", "trainer_state.pt")
            self.assertTrue(os.path.isfile(s2_best_meta_path))
            self.assertTrue(os.path.isfile(s2_latest_tstate))

            # Force stage2_best to have an unbeatable val_der=0.0, then resume with --auto_resume --resume stage1_best
            best_meta = json.loads(pathlib.Path(s2_best_meta_path).read_text(encoding="utf-8"))
            best_meta["val_der"] = 0.0
            pathlib.Path(s2_best_meta_path).write_text(json.dumps(best_meta), encoding="utf-8")
            tstate = torch.load(s2_latest_tstate, map_location="cpu")
            self.assertEqual(tstate["step"], 2)
            self.assertEqual(tstate["batches_done"], 2)

            # 3. Re-run Stage 2 cell with --auto_resume and --stage2_steps 4 (even though --resume points to stage1_best!)
            subprocess.run(
                common + [
                    "--stage", "stage2", "--stage2_steps", "4",
                    "--auto_resume", "--resume", os.path.join(out_dir, "stage1_best"),
                ],
                check=True,
            )
            tstate_after = torch.load(s2_latest_tstate, map_location="cpu")
            self.assertEqual(tstate_after["step"], 4)
            self.assertEqual(tstate_after["batches_done"], 4)
            # Confirm stage2_best (with val_der=0.0) was NOT overwritten by step 4's worse eval
            best_meta_after = json.loads(pathlib.Path(s2_best_meta_path).read_text(encoding="utf-8"))
            self.assertEqual(best_meta_after["step"], 2)
            self.assertEqual(best_meta_after["val_der"], 0.0)


if __name__ == "__main__":
    unittest.main()

