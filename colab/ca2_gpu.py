"""
CA2 GPU experiments (run in Google Colab, free T4). Called from ca2_gpu_experiments.ipynb.

Produces model OUTPUTS only (probabilities/embeddings). All metrics, statistics and
bias-corrected estimates are computed afterwards on CPU by src/12-15 so that every method
is scored by the same code.

Components
  E  Frozen sentence embeddings (sentence-transformers) for every paragraph -> logistic
     regression is fitted on CPU with CA1's nested, debate-grouped protocol.
  R  Fine-tuned RoBERTa-base classifier, CA1 outer folds (seeds 1-5), temporal and forward
     splits, and corpus-wide predictions (average of the 5 fold models = cross-prediction).
  L  Open instruction-tuned LLM used as a codebook-following annotator. No generation:
     the next-token distribution over the option numbers is read in one forward pass, so
     outputs are deterministic and come with a probability for every frame (calibration).
     Prompt variants: codebook (zero-shot), short (definitions only), fewshot (codebook +
     6 pilot examples, never evaluation items), codebook_rev (option order reversed).

Every output file is written to OUT_DIR immediately; finished steps are skipped on re-run,
so a Colab disconnect only loses the step that was running.
"""

import json
import math
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

FRAMES6 = ["ECON", "ENERGY", "CLIMATE", "FAIR", "GOV", "OTHER"]
FRAMES7 = FRAMES6 + ["IRREL"]
SEEDS = [1, 2, 3, 4, 5]

CFG = {
    "embed_model": "sentence-transformers/all-mpnet-base-v2",
    "encoder_model": "FacebookAI/roberta-base",
    "encoder": {"lr": 2e-5, "epochs": 8, "batch_size": 16, "max_len": 256, "warmup": 0.1,
                "weight_decay": 0.01, "class_weighted_loss": True},
    "llm_model": "Qwen/Qwen3-8B",
    "llm_fallback_model": "Qwen/Qwen2.5-7B-Instruct",
    "llm_small_model": "Qwen/Qwen3-4B",
    "llm_max_len": 4096,
    "llm_max_words": 450,           # paragraphs longer than this are cut for the LLM (documented)
    "llm_batch_size": 8,
    "energy_llm_per_period": 500,   # random unlabelled energy paragraphs per period for the LLM
    "sample_seed": 42,
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(s):
    s = int(s)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# --------------------------------------------------------------------------- data
def load_data(data_dir):
    d = Path(data_dir)
    data = {k: pd.read_csv(d / f"{k}.csv") for k in
            ["gold_items", "pilot_fewshot", "corpus_dc", "corpus_energy", "energy_sample"]}
    data["codebook"] = (d / "codebook.md").read_text(encoding="utf-8")
    return data


# --------------------------------------------------------------------------- E: embeddings
def run_embeddings(data, out_dir, model_name=None, batch_size=64):
    out = Path(out_dir)
    sets = {"gold": data["gold_items"].text, "pilot": data["pilot_fewshot"].text,
            "dc": data["corpus_dc"].text, "energy": data["corpus_energy"].text}
    if all((out / f"emb_{k}.npy").exists() for k in sets):
        log("embeddings: done already")
        return
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(model_name or CFG["embed_model"], device=DEVICE)
    for k, texts in sets.items():
        p = out / f"emb_{k}.npy"
        if p.exists():
            continue
        t0 = time.time()
        e = m.encode(texts.tolist(), batch_size=batch_size, normalize_embeddings=True,
                     show_progress_bar=False, convert_to_numpy=True)
        np.save(p, e.astype(np.float16))
        log(f"embeddings {k}: {e.shape} in {time.time() - t0:.0f}s")


# --------------------------------------------------------------------------- R: fine-tuned encoder
class _TextDS(torch.utils.data.Dataset):
    def __init__(self, enc, labels=None):
        self.enc, self.labels = enc, labels

    def __len__(self):
        return len(self.enc["input_ids"])

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[i])
        return item


def _collate(tok):
    def f(batch):
        labels = [b.pop("labels") for b in batch] if "labels" in batch[0] else None
        out = tok.pad(batch, return_tensors="pt")
        if labels is not None:
            out["labels"] = torch.stack(labels)
        return out
    return f


def train_encoder(tok, model_name, texts, labels, seed, cfg=None, model_factory=None):
    """Fine-tune a sequence classifier with a fixed, pre-specified configuration."""
    from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup
    cfg = cfg or CFG["encoder"]
    seed = int(seed)
    set_seed(seed)
    y = np.array([FRAMES6.index(l) for l in labels])
    if model_factory is not None:
        model = model_factory()
    else:
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(FRAMES6))
    model.to(DEVICE)
    enc = tok(list(texts), truncation=True, max_length=cfg["max_len"])
    dl = torch.utils.data.DataLoader(_TextDS(enc, y), batch_size=cfg["batch_size"], shuffle=True,
                                     collate_fn=_collate(tok),
                                     generator=torch.Generator().manual_seed(seed))
    steps = cfg["epochs"] * len(dl)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sch = get_linear_schedule_with_warmup(opt, int(cfg["warmup"] * steps), steps)
    if cfg["class_weighted_loss"]:
        counts = np.bincount(y, minlength=len(FRAMES6)).astype(float)
        w = np.where(counts > 0, len(y) / (len(FRAMES6) * np.maximum(counts, 1)), 0.0)
        loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float, device=DEVICE))
    else:
        loss_fn = torch.nn.CrossEntropyLoss()
    use_amp = DEVICE == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    model.train()
    for _ in range(cfg["epochs"]):
        for b in dl:
            b = {k: v.to(DEVICE) for k, v in b.items()}
            lab = b.pop("labels")
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(**b).logits
            loss = loss_fn(logits.float(), lab)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sch.step()
    model.eval()
    return model


@torch.no_grad()
def predict_encoder(model, tok, texts, max_len=256, batch_size=64):
    enc = tok(list(texts), truncation=True, max_length=max_len)
    dl = torch.utils.data.DataLoader(_TextDS(enc), batch_size=batch_size, shuffle=False,
                                     collate_fn=_collate(tok))
    out = []
    for b in dl:
        b = {k: v.to(DEVICE) for k, v in b.items()}
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
            logits = model(**b).logits
        out.append(torch.softmax(logits.float(), -1).cpu().numpy())
    return np.concatenate(out)


def _probs_frame(ids, probs, extra=None):
    df = pd.DataFrame(probs, columns=[f"p_{f}" for f in FRAMES6])
    df.insert(0, "id", list(ids))
    df["pred"] = [FRAMES6[i] for i in probs.argmax(1)]
    if extra:
        for k, v in extra.items():
            df[k] = v
    return df


def run_encoder(data, out_dir, model_name=None, seeds=SEEDS, corpus_seeds=SEEDS, model_factory=None, tok=None):
    """CV (CA1 folds), temporal, forward and corpus-wide predictions for the fine-tuned encoder."""
    from transformers import AutoTokenizer
    out = Path(out_dir)
    model_name = model_name or CFG["encoder_model"]
    tok = tok or AutoTokenizer.from_pretrained(model_name)
    g = data["gold_items"]
    dc, en = data["corpus_dc"], data["corpus_energy"]
    max_len = CFG["encoder"]["max_len"]
    for s in seeds:
        p_oof = out / f"enc_cv_s{s}.csv"
        p_dc, p_en = out / f"enc_corpus_dc_s{s}.npy", out / f"enc_corpus_energy_s{s}.npy"
        need_corpus = s in corpus_seeds and not (p_dc.exists() and p_en.exists())
        if p_oof.exists() and not need_corpus:
            continue
        t0 = time.time()
        oof = np.zeros((len(g), len(FRAMES6)))
        acc_dc = np.zeros((len(dc), len(FRAMES6)))
        acc_en = np.zeros((len(en), len(FRAMES6)))
        for k in sorted(g[f"fold_s{s}"].unique()):
            tr, te = g[g[f"fold_s{s}"] != k], g[g[f"fold_s{s}"] == k]
            m = train_encoder(tok, model_name, tr.text, tr.gold_A, seed=1000 * s + k, model_factory=model_factory)
            oof[te.index] = predict_encoder(m, tok, te.text, max_len)
            if need_corpus:   # cross-prediction: average the fold models over the whole corpus
                acc_dc += predict_encoder(m, tok, dc.text, max_len) / 5
                acc_en += predict_encoder(m, tok, en.text, max_len) / 5
            del m
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
        _probs_frame(g.item_id, oof, {"fold": g[f"fold_s{s}"]}).to_csv(p_oof, index=False)
        if need_corpus:
            np.save(p_dc, acc_dc.astype(np.float32))
            np.save(p_en, acc_en.astype(np.float32))
        log(f"encoder seed {s}: CV{' + corpus' if need_corpus else ''} in {time.time() - t0:.0f}s")

    # temporal (train before -> test after, and reverse) and forward-in-time (train <=2024 -> test 2025-26)
    for s in seeds:
        p = out / f"enc_shift_s{s}.csv"
        if p.exists():
            continue
        rows = []
        for name, trm, tem in [
            ("before->after", g.split_temporal == "before", g.split_temporal == "after"),
            ("after->before", g.split_temporal == "after", g.split_temporal == "before"),
            ("forward<=2024->2025-26", g.split_forward == "train", g.split_forward == "test"),
        ]:
            tr, te = g[trm], g[tem]
            m = train_encoder(tok, model_name, tr.text, tr.gold_A, seed=7000 + s, model_factory=model_factory)
            pr = predict_encoder(m, tok, te.text, max_len)
            rows.append(_probs_frame(te.item_id, pr, {"split": name}))
            del m
        pd.concat(rows).to_csv(p, index=False)
        log(f"encoder seed {s}: shift splits done")


# --------------------------------------------------------------------------- L: LLM annotator
SHORT_DEFS = {
    "ECON": "Economic & investment: jobs, investment, tax, competitiveness, economic benefit (or lack of it).",
    "ENERGY": "Energy security & grid capacity: electricity demand, grid capacity, blackouts, security of supply, connections.",
    "CLIMATE": "Climate & environment: emissions, climate targets, renewables being used up, water, environmental damage.",
    "FAIR": "Fairness & cost to households: who pays, household bills, cost of living, prioritising public needs over big users.",
    "GOV": "Regulation, planning & governance: the rules or process itself (regulator decisions, connection policy, planning, strategies).",
    "OTHER": "On topic but no dominant frame: passing mention, procedural remark, or several frames with none dominant.",
    "IRREL": "Not about commercial data centres (e.g. a public-sector IT data centre or the National Biodiversity Data Centre).",
}

ENERGY_NOTE = ("NOTE: this paragraph comes from a general Dáil debate on electricity/energy and does not "
               "mention data centres. Apply the same frames to the energy issue: read 'presents data centres "
               "in terms of...' as 'presents the energy/electricity issue in terms of...'. Use IRREL only if the "
               "paragraph is not about electricity/energy policy at all.")


def codebook_core(codebook_md):
    """Task-1 (frame) definitions and tie-break rules from the CA1 codebook, verbatim."""
    start = codebook_md.index("## Task 1")
    end = codebook_md.index("## Task 2")
    return codebook_md[start:end].strip()


def option_block(order):
    return "\n".join(f"{i + 1} = {f}" for i, f in enumerate(order))


def cap_words(text, n=None):
    n = n or CFG["llm_max_words"]
    w = str(text).split()
    return text if len(w) <= n else " ".join(w[:n]) + " [...]"


def build_prompt(text, variant, codebook_md, fewshot=None, domain="dc"):
    text = cap_words(text)
    order = FRAMES7[::-1] if variant == "codebook_rev" else FRAMES7
    if variant == "short":
        guide = "Frames:\n" + "\n".join(f"- {f}: {SHORT_DEFS[f]}" for f in FRAMES7)
    else:
        guide = codebook_core(codebook_md)
    sys_msg = ("You are an expert annotator of Irish parliamentary (Dáil Éireann) debates. You label the "
               "DOMINANT frame of one paragraph using the research codebook below. Follow the definitions "
               "and tie-break rules exactly.")
    parts = [guide]
    if variant == "fewshot" and fewshot is not None:
        ex = "\n\n".join(f"Paragraph: \"{cap_words(r.text, 200)}\"\nFrame: {r.frame_A}" for r in fewshot.itertuples())
        parts.append("Labelled examples (from the annotators' pilot round):\n\n" + ex)
    user = "\n\n".join(parts)
    if domain == "energy":
        user += "\n\n" + ENERGY_NOTE
    user += (f"\n\nParagraph to label:\n\"\"\"\n{text}\n\"\"\"\n\nAnswer with the number of the dominant frame "
             f"only.\n{option_block(order)}")
    return sys_msg, user, order


def select_fewshot(pilot, seed=42):
    """One example per frame (6 frames) from the 30-item pilot, preferring items both annotators agreed on.
    The pilot was never used for evaluation, so the examples cannot leak test items."""
    rng = np.random.default_rng(seed)
    rows = []
    for f in FRAMES6:
        cand = pilot[pilot.frame_A == f]
        agreed = cand[cand.frame_B == f]
        pool = agreed if len(agreed) else cand
        if len(pool):
            rows.append(pool.iloc[rng.integers(len(pool))])
    fs = pd.DataFrame(rows)
    return fs.sample(frac=1, random_state=seed)   # shuffled order


class LLMScorer:
    def __init__(self, model_name, quant4=True, model=None, tok=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.model_name = model_name
        self.tok = tok or AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        if model is None:
            kw = {"dtype": torch.float16, "device_map": "auto"} if DEVICE == "cuda" else {}
            if quant4 and DEVICE == "cuda":
                from transformers import BitsAndBytesConfig
                kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
            try:
                model = AutoModelForCausalLM.from_pretrained(model_name, **kw)
            except TypeError:   # older transformers use torch_dtype
                kw["torch_dtype"] = kw.pop("dtype", None)
                model = AutoModelForCausalLM.from_pretrained(model_name, **kw)
        self.model = model.eval()
        self.digit_ids = []
        for i in range(1, len(FRAMES7) + 1):
            ids = self.tok.encode(str(i), add_special_tokens=False)
            assert len(ids) == 1, f"option '{i}' is not a single token: {ids}"
            self.digit_ids.append(ids[0])
        self.revision = getattr(self.model.config, "_commit_hash", None)

    def _last_logits(self, **kw):
        """Logits at the final position only (saves memory with 150k-token vocabularies)."""
        for extra in ({"logits_to_keep": 1}, {"num_logits_to_keep": 1}, {}):
            try:
                return self.model(**kw, **extra).logits[:, -1, :].float()
            except TypeError:
                continue
        raise RuntimeError("model forward failed")

    def render(self, sys_msg, user):
        msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user}]
        kw = {"tokenize": False, "add_generation_prompt": True}
        try:   # Qwen3: switch off the thinking block so the answer token comes first
            return self.tok.apply_chat_template(msgs, enable_thinking=False, **kw)
        except TypeError:
            return self.tok.apply_chat_template(msgs, **kw)

    @torch.no_grad()
    def score(self, prompts, batch_size=8, max_len=3072):
        """prompts: list of (sys, user, order). Returns (n, 7) probabilities in FRAMES7 order and the
        probability mass the model put on the 7 option tokens (a check that it is answering the task)."""
        n = len(prompts)
        probs = np.zeros((n, len(FRAMES7)))
        mass = np.zeros(n)
        rendered = [self.render(s, u) for s, u, _ in prompts]
        lens = [len(self.tok(r, add_special_tokens=False)["input_ids"]) for r in rendered]
        order_idx = np.argsort(lens)[::-1]   # longest first: fail fast on memory
        for b0 in range(0, n, batch_size):
            idx = order_idx[b0:b0 + batch_size]
            if max(lens[i] for i in idx) > max_len:
                raise ValueError(f"prompt of {max(lens[i] for i in idx)} tokens exceeds max_len={max_len}")
            enc = self.tok([rendered[i] for i in idx], return_tensors="pt", padding=True,
                           add_special_tokens=False).to(self.model.device)
            logits = self._last_logits(**enc)   # left padding -> last position is the answer slot
            p_all = torch.softmax(logits, -1)
            p_opt = p_all[:, self.digit_ids].cpu().numpy()
            for row, i in enumerate(idx):
                order = prompts[i][2]
                mass[i] = p_opt[row].sum()
                q = p_opt[row] / max(p_opt[row].sum(), 1e-12)
                for j, f in enumerate(order):
                    probs[i, FRAMES7.index(f)] = q[j]
        return probs, mass


    # ---- prefix caching: the codebook part of the prompt is identical for every paragraph in a set,
    # so its key/value cache is computed once per batch size and copied for each batch.
    SPLIT_MARK = 'Paragraph to label:\n"""\n'

    def _split(self, rendered):
        k = rendered.index(self.SPLIT_MARK) + len(self.SPLIT_MARK)
        return rendered[:k], rendered[k:]

    @torch.no_grad()
    def _prefix_cache(self, prefix_ids, bsz):
        ids = prefix_ids.repeat(bsz, 1)
        out = self.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True)
        return out.past_key_values

    @torch.no_grad()
    def score_cached(self, prompts, batch_size=8, max_len=3072):
        import copy
        rendered = [self.render(s, u) for s, u, _ in prompts]
        pieces = [self._split(r) for r in rendered]
        prefix = pieces[0][0]
        if any(p != prefix for p, _ in pieces):
            raise ValueError("prompts in one set must share the same prefix")
        dev = self.model.device
        pre_ids = self.tok(prefix, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
        P = pre_ids.shape[1]
        n = len(prompts)
        probs, mass = np.zeros((n, len(FRAMES7))), np.zeros(n)
        caches = {}
        try:
            for b0 in range(0, n, batch_size):
                idx = list(range(b0, min(n, b0 + batch_size)))
                B = len(idx)
                if B not in caches:
                    caches[B] = self._prefix_cache(pre_ids, B)
                # suffixes are LEFT-padded; padding sits between prefix and suffix and is masked out,
                # and explicit position ids keep the real suffix tokens contiguous after the prefix
                enc = self.tok([pieces[i][1] for i in idx], return_tensors="pt", padding=True,
                               add_special_tokens=False).to(dev)
                if P + enc["input_ids"].shape[1] > max_len:
                    raise ValueError(f"prompt exceeds max_len={max_len}")
                sm = enc["attention_mask"]
                am = torch.cat([torch.ones(B, P, dtype=sm.dtype, device=dev), sm], dim=1)
                pos = (P + sm.cumsum(1) - 1).clamp(min=P)
                logits = self._last_logits(input_ids=enc["input_ids"], attention_mask=am, position_ids=pos,
                                           past_key_values=copy.deepcopy(caches[B]), use_cache=True)
                p_opt = torch.softmax(logits, -1)[:, self.digit_ids].cpu().numpy()
                for row, i in enumerate(idx):
                    order = prompts[i][2]
                    mass[i] = p_opt[row].sum()
                    q = p_opt[row] / max(p_opt[row].sum(), 1e-12)
                    for j, f in enumerate(order):
                        probs[i, FRAMES7.index(f)] = q[j]
        finally:
            self.tok.padding_side = "left"
        return probs, mass

    def score_auto(self, prompts, batch_size=8, max_len=3072):
        """Use prefix caching when it reproduces plain scoring on the first prompts (checked once per
        prompt set); otherwise fall back to plain scoring. Either way the numbers are the same."""
        if getattr(self, "cache_ok", None) is not False:
            try:
                k = min(3, len(prompts))
                ref, _ = self.score(prompts[:k], batch_size=k, max_len=max_len)
                chk, _ = self.score_cached(prompts[:k], batch_size=k, max_len=max_len)
                diff = float(np.abs(ref - chk).max())
                if diff < 2e-2:
                    self.cache_ok = True
                    self.cache_maxdiff = max(getattr(self, "cache_maxdiff", 0.0), diff)
                    return self.score_cached(prompts, batch_size=batch_size, max_len=max_len)
                log(f"prefix cache check failed (max diff {diff:.4f}); using plain scoring")
                self.cache_ok = False
            except Exception as e:   # API differences between transformers versions
                log(f"prefix cache unavailable ({type(e).__name__}: {e}); using plain scoring")
                self.cache_ok = False
        return self.score(prompts, batch_size=batch_size, max_len=max_len)


def _llm_frame(ids, probs7, mass, extra=None):
    df = pd.DataFrame(probs7, columns=[f"p7_{f}" for f in FRAMES7])
    six = probs7[:, :6] / np.maximum(probs7[:, :6].sum(1, keepdims=True), 1e-12)
    for j, f in enumerate(FRAMES6):
        df[f"p_{f}"] = six[:, j]
    df.insert(0, "id", list(ids))
    df["pred"] = [FRAMES6[i] for i in six.argmax(1)]
    df["pred7"] = [FRAMES7[i] for i in probs7.argmax(1)]
    df["option_mass"] = mass
    if extra:
        for k, v in extra.items():
            df[k] = v
    return df


def run_llm(data, out_dir, scorer, tag="main", variants=("codebook", "short", "fewshot", "codebook_rev"),
            corpus=True, batch_size=None, chunk=400):
    out = Path(out_dir)
    bs = batch_size or CFG["llm_batch_size"]
    cb = data["codebook"]
    fs = select_fewshot(data["pilot_fewshot"])
    fs[["item_id", "frame_A", "frame_B"]].to_csv(out / "llm_fewshot_examples.csv", index=False)
    g = data["gold_items"]

    def run_set(name, ids, texts, variant, domain):
        p = out / f"llm_{tag}_{name}_{variant}.csv"
        if p.exists():
            return
        parts, t0 = [], time.time()
        part_dir = out / "_parts"
        part_dir.mkdir(exist_ok=True)
        for c0 in range(0, len(texts), chunk):   # chunked checkpoints for long runs
            pp = part_dir / f"{p.stem}_{c0:06d}.csv"
            if pp.exists():
                parts.append(pd.read_csv(pp))
                continue
            sub_t, sub_i = texts[c0:c0 + chunk], ids[c0:c0 + chunk]
            prompts = [build_prompt(t, variant, cb, fs, domain) for t in sub_t]
            pr, ms = scorer.score_auto(prompts, batch_size=bs, max_len=CFG["llm_max_len"])
            df = _llm_frame(sub_i, pr, ms)
            df.to_csv(pp, index=False)
            parts.append(df)
        pd.concat(parts).to_csv(p, index=False)
        log(f"LLM[{tag}] {name}/{variant}: n={len(texts)} in {time.time() - t0:.0f}s")

    for v in variants:
        run_set("gold", g.item_id.tolist(), g.text.tolist(), v, "dc")
    es = data["energy_sample"]
    run_set("energysample", es.item_id.tolist(), es.text.tolist(), variants[0], "energy")
    if corpus:
        dc = data["corpus_dc"]
        run_set("dc", dc.uid.tolist(), dc.text.tolist(), variants[0], "dc")
        en = energy_llm_subsample(data["corpus_energy"])
        run_set("energysub", en.uid.tolist(), en.text.tolist(), variants[0], "energy")


def energy_llm_subsample(en):
    """Simple random sample of up to N unlabelled paragraphs per period (the LLM is too slow for
    all 10,418). Shares estimated from this sample are unbiased for the period; the extra sampling
    variance is carried into the bootstrap on CPU."""
    n = CFG["energy_llm_per_period"]
    parts = []
    for p, sub in en.groupby("period"):
        parts.append(sub.sample(min(n, len(sub)), random_state=CFG["sample_seed"]))
    return pd.concat(parts).sort_values("uid")


# --------------------------------------------------------------------------- provenance
def write_run_info(out_dir, extra=None):
    import importlib
    info = {"date_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "config": CFG,
            "python": platform.python_version(), "device": DEVICE,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    for lib in ["torch", "transformers", "sentence_transformers", "bitsandbytes", "accelerate"]:
        try:
            info[lib] = importlib.import_module(lib).__version__
        except Exception:
            info[lib] = None
    if extra:
        info.update(extra)
    p = Path(out_dir) / "run_info.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update(info)
    p.write_text(json.dumps(old, indent=2, default=str))
    return old
