"""LoRA fine-tuning of a small instruction model (Qwen2.5-0.5B-Instruct) and greedy JSON decoding, with caching.

Training: PEFT LoRA on every attention and MLP projection, one epoch, bf16 base weights with fp32 adapters, loss on
the answer tokens only. The language-model head is applied only at answer positions, which keeps the 151k-word
vocabulary from materialising a full logits tensor for every prompt token.

Decoding: greedy, either free or constrained. The constrained decoder is a ``LogitsProcessor`` that, at every step,
keeps the highest-scoring token whose text keeps the output a prefix of the record grammar
(``schema.output_regex``, checked with the ``regex`` module's partial matching) and allows end-of-sequence only once
the record is complete. Every output is therefore a syntactically valid record.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import regex
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList, get_linear_schedule_with_warmup

from extractlab.schema import output_regex

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@dataclass(frozen=True)
class LoraSettings:
    model_id: str = BASE_MODEL
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    lr: float = 2e-4
    epochs: int = 1
    batch_size: int = 8
    max_length: int = 768
    warmup_frac: float = 0.05
    weight_decay: float = 0.0
    seed: int = 0
    max_steps: int | None = None  # smoke runs only


def cache_key(payload: dict) -> str:
    """Short stable hash of anything JSON-serialisable."""
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:12]


def device() -> torch.device:
    """CUDA when available, unless ``EXTRACTLAB_DEVICE`` names a device (e.g. ``cpu``)."""
    if os.getenv("EXTRACTLAB_DEVICE"):
        return torch.device(os.environ["EXTRACTLAB_DEVICE"])
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_base(model_id: str = BASE_MODEL):
    """Tokenizer and bf16 model (fp32 on CPU) on the default device, in eval mode."""
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    dtype = torch.bfloat16 if device().type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device()).eval()
    return tok, model


def prompt_text(tok, messages: list[dict]) -> str:
    """Chat-formatted prompt ending with the assistant header."""
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def encode_pair(tok, messages: list[dict], target: str, max_length: int) -> tuple[list[int], list[int]]:
    """Token ids of prompt + target + end-of-turn, and labels that mask the prompt (-100)."""
    p = tok(prompt_text(tok, messages), add_special_tokens=False)["input_ids"]
    t = tok(target + "<|im_end|>", add_special_tokens=False)["input_ids"]
    if len(p) + len(t) > max_length:  # cut the narrative tail, keep the closing turn and assistant header
        head = 5
        p = p[: max_length - len(t) - head] + p[-head:]
    return p + t, [-100] * len(p) + t


def _bucketed(lengths: np.ndarray, batch_size: int, rng: np.random.Generator, pool: int = 20) -> list[np.ndarray]:
    """Shuffled batches of similar length (sorted inside random pools of ``pool`` batches)."""
    perm = rng.permutation(len(lengths))
    batches = []
    for s in range(0, len(perm), batch_size * pool):
        block = perm[s: s + batch_size * pool]
        block = block[np.argsort(lengths[block], kind="stable")]
        batches += [block[i: i + batch_size] for i in range(0, len(block), batch_size)]
    return [batches[i] for i in rng.permutation(len(batches))]


def _pad_right(seqs: list[list[int]], value: int) -> torch.Tensor:
    width = max(len(s) for s in seqs)
    out = torch.full((len(seqs), width), value, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s)
    return out


@dataclass
class TrainResult:
    adapter_dir: Path
    history: list[dict] = field(default_factory=list)
    train_seconds: float = 0.0
    tokens: int = 0
    trainable_params: int = 0
    cached: bool = False


def train_lora(cfg: LoraSettings, pairs: list[tuple[list[dict], str]], out_dir: Path, log=print) -> TrainResult:
    """Fine-tune LoRA adapters on (messages, target JSON) pairs; skipped when ``out_dir`` holds a finished run."""
    done = out_dir / "train_log.json"
    if done.exists():
        meta = json.loads(done.read_text())
        return TrainResult(out_dir, meta["history"], meta["train_seconds"], meta["tokens"], meta["trainable_params"], True)

    from peft import LoraConfig, get_peft_model

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    dev = device()
    tok = AutoTokenizer.from_pretrained(cfg.model_id)
    model = AutoModelForCausalLM.from_pretrained(cfg.model_id, dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32).to(dev)
    model.config.use_cache = False
    # Activation checkpointing keeps peak memory near 2 GB; without it a batch of 8 needs ~9 GB, which on a 6 GB
    # laptop GPU spills into shared memory and runs about 10x slower.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    peft_cfg = LoraConfig(r=cfg.r, lora_alpha=cfg.alpha, lora_dropout=cfg.dropout, target_modules=list(cfg.target_modules),
                          task_type="CAUSAL_LM")
    model = get_peft_model(model, peft_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    inner = model.get_base_model()

    enc = [encode_pair(tok, m, t, cfg.max_length) for m, t in pairs]
    lengths = np.array([len(ids) for ids, _ in enc])
    n_batches = math.ceil(len(enc) / cfg.batch_size)
    steps = cfg.epochs * n_batches if cfg.max_steps is None else min(cfg.max_steps, cfg.epochs * n_batches)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, int(cfg.warmup_frac * steps)), steps)

    history, step, tokens = [], 0, 0
    model.train()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for epoch in range(cfg.epochs):
        for idx in _bucketed(lengths, cfg.batch_size, rng):
            if step >= steps:
                break
            ids = _pad_right([enc[i][0] for i in idx], tok.pad_token_id).to(dev)
            labels = _pad_right([enc[i][1] for i in idx], -100).to(dev)
            mask = _pad_right([[1] * len(enc[i][0]) for i in idx], 0).to(dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                hidden = inner.model(input_ids=ids, attention_mask=mask).last_hidden_state
                target = labels[:, 1:]
                keep = target != -100
                logits = inner.lm_head(hidden[:, :-1][keep])
            loss = F.cross_entropy(logits.float(), target[keep])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            step += 1
            tokens += int(mask.sum())
            if step % 25 == 0 or step == 1 or step == steps:
                history.append({"step": step, "epoch": epoch + 1, "loss": float(loss.item()), "lr": scheduler.get_last_lr()[0],
                                "seconds": time.perf_counter() - t0})
                log(f"  lora step {step}/{steps}: loss {loss.item():.4f}")
    if dev.type == "cuda":
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t0
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    meta = {"settings": asdict(cfg), "history": history, "train_seconds": train_s, "tokens": tokens,
            "trainable_params": trainable, "examples": len(enc), "steps": steps,
            "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else None}
    done.write_text(json.dumps(meta, indent=2))
    del model, inner
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return TrainResult(out_dir, history, train_s, tokens, trainable, False)


def load_adapter(base_model, adapter_dir: Path):
    """Base model with the trained LoRA adapter merged in (eval mode)."""
    from peft import PeftModel

    return PeftModel.from_pretrained(base_model, str(adapter_dir)).merge_and_unload().eval()


_VOCAB_TEXT: dict[str, list[str | None]] = {}


def vocab_text(tok) -> list[str | None]:
    """Decoded text of every token id (None for special and added tokens), computed once per tokenizer."""
    key = f"{tok.name_or_path}:{len(tok)}"
    if key not in _VOCAB_TEXT:
        special = set(tok.all_special_ids) | set(getattr(tok, "added_tokens_decoder", {}).keys())
        _VOCAB_TEXT[key] = [None if i in special else tok.decode([i]) for i in range(len(tok))]
    return _VOCAB_TEXT[key]


def ranked(row: torch.Tensor, k: int) -> list[int]:
    """Token ids of the ``k`` best scores (plus any tied with the k-th), best first, ties broken by the lower id.

    This is the order ``argmax`` uses. bf16 logits tie often (e.g. ``",`` and ``"],`` with the same score), and
    ``torch.topk`` does not promise an order among equal values, so without this the constrained decoder could take
    a different branch than free greedy decoding even where the free choice is valid.
    """
    kth = torch.topk(row, min(k, row.numel())).values[-1]
    idx = torch.nonzero(row >= kth).flatten()
    return [i for _, i in sorted(zip((-row[idx]).tolist(), idx.tolist()))]


class RegexConstraint(LogitsProcessor):
    """Greedy constrained decoding: keep only the best-scoring token that keeps the text a prefix of ``pattern``."""

    def __init__(self, tok, prompt_len: int, pattern: str | None = None, top_k: int = 32) -> None:
        self.rx = regex.compile(pattern or output_regex())
        self.prompt_len = prompt_len
        self.top_k = top_k
        self.eos = tok.convert_tokens_to_ids("<|im_end|>")
        self.pad = tok.pad_token_id
        self.text = vocab_text(tok)
        self.steps = 0  # decoding steps seen (unfinished rows)
        self.interventions = 0  # steps where the best-scoring token was not allowed

    def _ok(self, s: str) -> bool:
        return self.rx.fullmatch(s, partial=True) is not None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        out = torch.full_like(scores, float("-inf"))
        gen = input_ids[:, self.prompt_len:].tolist()
        for b, ids in enumerate(gen):
            if self.eos in ids or self.pad in ids:
                out[b, self.pad] = 0.0
                continue
            prefix = "".join(self.text[i] or "" for i in ids)
            best = int(torch.argmax(scores[b]))
            self.steps += 1
            if self.rx.fullmatch(prefix) is not None:
                chosen = self.eos
            else:
                chosen = None
                for cand in ranked(scores[b], self.top_k):
                    t = self.text[cand] if cand < len(self.text) else None
                    if t and self._ok(prefix + t):
                        chosen = cand
                        break
                if chosen is None:  # slow path: walk the whole vocabulary in score order (stable: lower id first)
                    for cand in torch.sort(scores[b], descending=True, stable=True).indices.tolist():
                        t = self.text[cand] if cand < len(self.text) else None
                        if t and self._ok(prefix + t):
                            chosen = cand
                            break
                chosen = self.eos if chosen is None else chosen
            self.interventions += int(chosen != best)
            out[b, chosen] = 0.0
        return out


@torch.no_grad()
def generate(model, tok, prompts: list[list[dict]], constrained: bool, max_new_tokens: int = 128,
             batch_size: int = 16, stats: dict | None = None) -> list[str]:
    """Greedy decoding for a list of chat prompts (left-padded batches); returns the decoded replies.

    With ``constrained`` and a ``stats`` dict, adds the number of decoding steps and of steps where the constraint
    overrode the model's best token (``steps``, ``interventions``).
    """
    dev = device()
    texts = [prompt_text(tok, m) for m in prompts]
    order = np.argsort([len(t) for t in texts], kind="stable")
    replies: list[str] = [""] * len(texts)
    eos = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    for s in range(0, len(order), batch_size):
        idx = order[s: s + batch_size]
        batch = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        plen = batch["input_ids"].shape[1]
        constraint = RegexConstraint(tok, plen) if constrained else None
        out = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False,
                             logits_processor=LogitsProcessorList([constraint]) if constraint else None,
                             eos_token_id=eos, pad_token_id=tok.pad_token_id, temperature=None, top_p=None, top_k=None,
                             repetition_penalty=1.0)
        for j, i in enumerate(idx):
            replies[i] = tok.decode(out[j, plen:], skip_special_tokens=True).strip()
        if constraint is not None and stats is not None:
            stats["steps"] = stats.get("steps", 0) + constraint.steps
            stats["interventions"] = stats.get("interventions", 0) + constraint.interventions
    return replies


@torch.no_grad()
def time_single(model, tok, prompts: list[list[dict]], constrained: bool, max_new_tokens: int = 128) -> list[float]:
    """Wall-clock seconds per prompt at batch size 1 (the latency of one request)."""
    out = []
    for m in prompts:
        if device().type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        generate(model, tok, [m], constrained, max_new_tokens, batch_size=1)
        if device().type == "cuda":
            torch.cuda.synchronize()
        out.append(time.perf_counter() - t0)
    return out
