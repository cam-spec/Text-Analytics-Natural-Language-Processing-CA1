"""
Offline smoke test for colab/ca2_gpu.py (no GPU, no model downloads).
Builds a tiny tokenizer and tiny random RoBERTa / Qwen2 models, runs every code path on a
small slice of the real data, and checks that batched left-padded LLM scoring equals
one-at-a-time scoring. Run: python colab/test_ca2_gpu_local.py <data_dir>
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import ca2_gpu as G  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders  # noqa: E402
from transformers import (PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM,  # noqa: E402
                          RobertaConfig, RobertaForSequenceClassification)

data_dir = sys.argv[1]
data = G.load_data(data_dir)
# small slice so CPU finishes quickly, keep fold structure valid
g = data["gold_items"].copy()
data["gold_items"] = g
data["corpus_dc"] = data["corpus_dc"].head(40)
data["corpus_energy"] = data["corpus_energy"].head(60).assign(period=lambda d: d.period)
data["energy_sample"] = data["energy_sample"].head(12)

# --- tiny tokenizer trained on the corpus
tk = Tokenizer(models.BPE(unk_token="<unk>"))
tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tk.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(vocab_size=800, special_tokens=["<pad>", "<s>", "</s>", "<unk>", "<mask>"],
                              initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
tk.train_from_iterator(list(g.text) + [data["codebook"]] * 3, trainer)
tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", bos_token="<s>", eos_token="</s>",
                              unk_token="<unk>", mask_token="<mask>", model_max_length=512)
tok.chat_template = ("{% for m in messages %}<s>{{ m['role'] }}\n{{ m['content'] }}</s>\n{% endfor %}"
                     "{% if add_generation_prompt %}<s>assistant\n{% endif %}")
V = len(tok)

# --- encoder path
G.CFG["encoder"].update(epochs=1, batch_size=16, max_len=64)
def enc_factory():
    torch.manual_seed(0)
    return RobertaForSequenceClassification(RobertaConfig(
        vocab_size=V, hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64,
        max_position_embeddings=80, num_labels=6, pad_token_id=tok.pad_token_id))

out = Path(tempfile.mkdtemp())
G.run_encoder(data, out, model_name="tiny", seeds=[1], corpus_seeds=[1], model_factory=enc_factory, tok=tok)
import pandas as pd  # noqa: E402
cv = pd.read_csv(out / "enc_cv_s1.csv")
assert len(cv) == len(g) and np.allclose(cv.filter(like="p_").sum(1), 1, atol=1e-4)
assert np.load(out / "enc_corpus_dc_s1.npy").shape == (40, 6)
sh = pd.read_csv(out / "enc_shift_s1.csv")
assert set(sh.split) == {"before->after", "after->before", "forward<=2024->2025-26"}
print("encoder path OK:", sorted(p.name for p in out.iterdir()))

# --- LLM path
torch.manual_seed(0)
qm = Qwen2ForCausalLM(Qwen2Config(vocab_size=V, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                                  num_key_value_heads=2, intermediate_size=64, max_position_embeddings=8192,
                                  pad_token_id=tok.pad_token_id))
sc = G.LLMScorer("tiny-llm", model=qm, tok=tok)
fs = G.select_fewshot(data["pilot_fewshot"])
assert len(fs) == 6 and set(fs.frame_A) == set(G.FRAMES6), fs.frame_A.tolist()
prompts = [G.build_prompt(t, v, data["codebook"], fs, d) for t in g.text[:5]
           for v, d in [("codebook", "dc"), ("fewshot", "dc"), ("codebook_rev", "energy"), ("short", "dc")]]
pb, mb = sc.score(prompts, batch_size=8, max_len=8192)
p1, m1 = sc.score(prompts, batch_size=1, max_len=8192)
print("max |batched - single| prob diff:", float(np.abs(pb - p1).max()))
assert np.abs(pb - p1).max() < 1e-4, "left-padded batching changes the scores"
assert np.allclose(pb.sum(1), 1)
# prefix-cached scoring must equal plain scoring (same variant/domain = same prefix)
for v, d in [("codebook", "dc"), ("fewshot", "dc"), ("codebook_rev", "energy"), ("short", "dc")]:
    pr = [G.build_prompt(t, v, data["codebook"], fs, d) for t in g.text[:11]]
    a, _ = sc.score(pr, batch_size=4, max_len=8192)
    b, _ = sc.score_cached(pr, batch_size=4, max_len=8192)
    print(f"cache vs plain [{v}/{d}] max diff:", float(np.abs(a - b).max()))
    assert np.abs(a - b).max() < 1e-4
c, _ = sc.score_auto(pr, batch_size=4, max_len=8192)
assert sc.cache_ok is True and np.abs(c - a).max() < 1e-4
# reversed order must map back to the same frame columns: check mapping with a fake distribution
s, u, order = G.build_prompt("x", "codebook_rev", data["codebook"])
assert order[0] == "IRREL" and "1 = IRREL" in u
assert "Tie-break rules" in u and "Task 2" not in u
s, u, _ = G.build_prompt("x", "codebook", data["codebook"], domain="energy")
assert "does not mention data centres" in u
G.CFG["energy_llm_per_period"] = 5
G.CFG["llm_max_len"] = 8192
G.run_llm(data, out, sc, tag="t", corpus=True, batch_size=4, chunk=7)
for n in ["llm_t_gold_codebook", "llm_t_gold_fewshot", "llm_t_gold_short", "llm_t_gold_codebook_rev",
          "llm_t_energysample_codebook", "llm_t_dc_codebook", "llm_t_energysub_codebook"]:
    d = pd.read_csv(out / f"{n}.csv")
    assert np.allclose(d.filter(regex="^p_").sum(1), 1, atol=1e-6), n
print("gold rows", len(pd.read_csv(out / "llm_t_gold_codebook.csv")), "energysub rows",
      len(pd.read_csv(out / "llm_t_energysub_codebook.csv")))
# rerun is a no-op (resume)
G.run_llm(data, out, sc, tag="t", corpus=True, batch_size=4, chunk=7)
info = G.write_run_info(out, {"test": True})
print("run_info keys:", list(info)[:6])
print("ALL LOCAL TESTS PASSED")
