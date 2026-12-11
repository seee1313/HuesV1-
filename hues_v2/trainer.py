"""Memory-efficient training pipeline for HuesV2 & BaselineGPT (APOLLO/AdamW + Packing + CPU/CUDA)."""

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import torch
import torch.nn as nn

from .apollo import ApolloOptimizer, clip_grad_norm_safe
from .sleep import build_nested_param_groups
from .tags import infer_tags_from_text, tags_to_multihot
from .tokenizer import ByteBPETokenizer


@dataclass
class TrainConfig:
    max_steps: int = 100
    max_seconds: float = 0.0
    batch_size: int = 2
    grad_accum_steps: int = 1
    seq_len: int = 256
    lr: float = 1e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 10
    apollo_rank: int = 16
    optimizer_type: str = "apollo"  # "apollo" or "adamw"
    weight_decay: float = 0.01
    freeze_stem: bool = False
    # Warm-start trick: keep the Brainstem frozen for the first N steps so the first
    # (most expensive) gradient steps only touch the Cortex, then unfreeze it.
    freeze_stem_batches: int = 0
    nested_lr: bool = False
    use_bfloat16: bool = False
    amp_mode: str = "auto"  # "auto", "bf16", "fp16", "none"
    device: str = "auto"  # "auto", "cpu", "cuda"
    pack_sequences: bool = False
    mtp_every: int = 1
    stem_loops: int | None = None
    use_compile: bool = False
    eval_interval: int = 25
    save_interval: int = 50
    log_interval: int = 5
    val_fraction: float = 0.1
    # HuesV2.1 threshold router: number of steps during which `b_e` is re-fitted on each
    # batch instead of being moved by the controller. A fresh router's admission rate varies
    # by ~2x between batches, so this is what keeps the first thousands of tokens at the
    # requested expert count; afterwards the controller holds it.
    gate_warmup_steps: int = 50
    # Learning-rate multiplier for `router` / `tag_prior_proj` (threshold routing). The
    # admission decision is a hard threshold on `z`, so experts-per-token is a step function of
    # the router weights: at the main LR one optimizer step moved the ept of the *same batch* by
    # 0.58 on average (up to 2.0 in one layer), which the slow `b_e` controller cannot follow.
    router_lr_scale: float = 1.0
    save_optimizer: bool = False
    # Split each micro-batch into sub-batches for forward/backward and accumulate the
    # gradients (an "empty_cache-friendly" micro-batch). Gives the same math with a
    # fraction of the activation memory - the key lever for T4/8-15GB cards.
    micro_batch_size: int = 0
    seed: int = 42


def resolve_device(device_spec: str = "auto") -> torch.device:
    spec = (device_spec or "auto").lower()
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if spec == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested via --device cuda, but torch.cuda.is_available() is False")
    return torch.device(spec)


def pack_training_samples(
    samples: list[tuple[list[int], torch.Tensor]],
    seq_len: int = 256,
    seed: int = 42,
) -> list[tuple[list[int], torch.Tensor]]:
    """
    Pack variable-length tokenized documents into full seq_len chunks:
    - Large pools (>=16 docs): contiguous stream packing (0 <pad> tokens, enabling
      fast causal SDPA without 4D padding masks).
    - Small pools (<16 docs): boundary-preserving concatenation up to seq_len.
    """
    if not samples or seq_len < 8:
        return list(samples)

    rng = random.Random(seed)
    order = list(range(len(samples)))
    rng.shuffle(order)

    def _expand_tags(ids_len: int, t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 2:
            return t[:ids_len]
        return t.unsqueeze(0).expand(ids_len, -1)

    if len(samples) >= 16:
        packed_stream: list[tuple[list[int], torch.Tensor]] = []
        buf_ids: list[int] = []
        buf_tags: list[torch.Tensor] = []
        buf_len = 0
        # Keep memory compact (bool for binary tags -> 4x smaller than float32 on 50M+ tok corpora)
        first_t = samples[order[0]][1]
        use_bool_tags = bool(((first_t == 0) | (first_t == 1)).all())

        for idx in order:
            ids, t_vec = samples[idx]
            if len(ids) < 3:
                continue
            if len(ids) > seq_len:
                ids = ids[:seq_len]
            t_exp = _expand_tags(len(ids), t_vec)
            if use_bool_tags:
                t_exp = t_exp.bool()
            buf_ids.extend(ids)
            buf_tags.append(t_exp)
            buf_len += len(ids)

            while buf_len >= seq_len:
                cat_tags = buf_tags[0] if len(buf_tags) == 1 else torch.cat(buf_tags, dim=0)
                packed_stream.append((buf_ids[:seq_len], cat_tags[:seq_len].clone()))
                buf_ids = buf_ids[seq_len:]
                rem_tags = cat_tags[seq_len:]
                buf_len = len(buf_ids)
                buf_tags = [rem_tags] if rem_tags.shape[0] > 0 else []

        if not packed_stream and buf_len >= 3:
            cat_tags = buf_tags[0] if len(buf_tags) == 1 else torch.cat(buf_tags, dim=0)
            packed_stream.append((buf_ids, cat_tags))
        return packed_stream if packed_stream else list(samples)

    packed: list[tuple[list[int], torch.Tensor]] = []
    cur_ids: list[int] = []
    cur_tags: list[torch.Tensor] = []

    for idx in order:
        ids, t_vec = samples[idx]
        if len(ids) < 3:
            continue
        if len(ids) > seq_len:
            ids = ids[:seq_len]
        t_seq = _expand_tags(len(ids), t_vec)

        if cur_ids and len(cur_ids) + len(ids) > seq_len:
            if len(cur_ids) >= 3:
                packed.append((cur_ids, torch.cat(cur_tags, dim=0)))
            cur_ids = []
            cur_tags = []

        cur_ids.extend(ids)
        cur_tags.append(t_seq)
        if len(cur_ids) >= seq_len - 4:
            packed.append((cur_ids[:seq_len], torch.cat(cur_tags, dim=0)[:seq_len]))
            cur_ids = []
            cur_tags = []

    if len(cur_ids) >= 3:
        packed.append((cur_ids, torch.cat(cur_tags, dim=0)))

    return packed if packed else list(samples)


def load_training_samples(
    corpus_path: str | Path,
    tokenizer: ByteBPETokenizer,
    num_tags: int,
    seq_len: int = 256,
    max_chunks: int | None = None,
    use_cache: bool = False,
) -> list[tuple[list[int], torch.Tensor]]:
    """
    Load JSONL (from prepare-huesos / prepare-dataset) or plain text file
    into tokenized chunks + anchor tags, with optional disk token cache.
    """
    p = Path(corpus_path)
    if not p.exists():
        raise FileNotFoundError(f"Corpus file not found: {corpus_path}")

    cache_file: Path | None = None
    stat = p.stat()
    cache_key = f"{tokenizer.signature()}_{num_tags}_{seq_len}_{max_chunks}_{stat.st_size}_{int(stat.st_mtime)}"
    cache_hash = hashlib.sha1(cache_key.encode("utf-8")).hexdigest()[:12]
    if use_cache:
        cache_file = p.with_name(f".{p.name}.{cache_hash}.tokcache.pt")
        if cache_file.exists():
            try:
                cached = torch.load(cache_file, map_location="cpu", weights_only=True)
                if isinstance(cached, list):
                    return cached
            except Exception:
                pass

    samples: list[tuple[list[int], torch.Tensor]] = []
    with p.open("r", encoding="utf-8", errors="ignore") as f:
        for line_idx, line in enumerate(f, start=1):
            if line_idx % 25000 == 0:
                print(f"  [tok] processed {line_idx:,} lines -> {len(samples):,} chunks...", flush=True)
            raw = line.strip()
            if not raw:
                continue
            rel_path = ""
            kind = ""
            if p.suffix == ".jsonl":
                try:
                    obj = json.loads(raw)
                    text = str(obj.get("text", ""))
                    rel_path = str(obj.get("rel_path", ""))
                    kind = str(obj.get("kind", ""))
                except json.JSONDecodeError:
                    text = raw
            else:
                text = raw

            if not text.strip():
                continue
            tag_ids = infer_tags_from_text(text, rel_path=rel_path, kind=kind)
            tag_vec = tags_to_multihot(tag_ids, num_tags=num_tags)
            ids = tokenizer.encode(text, add_bos=True, add_eos=True)
            if len(ids) < 3:
                continue

            stride = max(16, seq_len - 16)
            if len(ids) <= seq_len:
                samples.append((ids, tag_vec))
            else:
                for start in range(0, len(ids) - 2, stride):
                    chunk = ids[start : start + seq_len]
                    if len(chunk) >= 4:
                        samples.append((chunk, tag_vec))
                    if max_chunks is not None and len(samples) >= max_chunks:
                        break
            if max_chunks is not None and len(samples) >= max_chunks:
                break

    if use_cache and cache_file is not None and samples:
        try:
            torch.save(samples, cache_file)
        except OSError:
            pass
    return samples


def _ensure_dense_embeddings_for_adamw(model: nn.Module) -> None:
    """Convert any sparse Embedding modules to dense when AdamW is explicitly selected."""
    for mod in model.modules():
        if isinstance(mod, nn.Embedding) and mod.sparse:
            mod.sparse = False


class HuesV2Trainer:
    """Streaming trainer for HuesV2Model & BaselineGPT with APOLLO/AdamW & validation PPL tracking."""

    def __init__(
        self,
        model: nn.Module,
        cfg: TrainConfig,
        pad_id: int = 0,
    ) -> None:
        self.cfg = cfg
        self.pad_id = pad_id
        self.global_step = 0
        # Set from the current step/micro-batch layout so the router bias update is
        # identical for any (grad_accum, micro_batch) combination.
        self._meta_accum = 1
        self._defer_moe_bias = True

        self.device = resolve_device(cfg.device)
        model.to(self.device)
        self.base_model = model
        self._is_hues_v2 = hasattr(model, "stem") and hasattr(model, "cortex")

        if cfg.optimizer_type == "adamw":
            _ensure_dense_embeddings_for_adamw(model)

        if cfg.use_compile and hasattr(torch, "compile"):
            try:
                self.model: nn.Module = torch.compile(model)
            except Exception as exc:
                print(f"[warn] torch.compile disabled ({type(exc).__name__}: {exc})", flush=True)
                self.model = model
        else:
            self.model = model

        if (cfg.nested_lr or cfg.freeze_stem) and self._is_hues_v2:
            groups = build_nested_param_groups(
                self.base_model,
                base_lr=cfg.lr,
                freeze_stem=cfg.freeze_stem,
            )
        else:
            groups = [
                {
                    "params": [p for p in self.base_model.parameters() if p.requires_grad],
                    "lr": cfg.lr,
                }
            ]
        self.base_group_lrs = [g["lr"] for g in groups]
        if self._is_hues_v2 and float(getattr(self.cfg, "router_lr_scale", 1.0)) != 1.0:
            self._split_router_param_group(groups, float(self.cfg.router_lr_scale))
            self.base_group_lrs = [g["lr"] for g in groups]

        if cfg.optimizer_type == "adamw":
            self.optimizer: torch.optim.Optimizer = torch.optim.AdamW(
                groups, lr=cfg.lr, weight_decay=cfg.weight_decay
            )
        else:
            self.optimizer = ApolloOptimizer(
                groups,
                lr=cfg.lr,
                rank=cfg.apollo_rank,
                weight_decay=cfg.weight_decay,
            )

        self.amp_dtype = self._resolve_amp_dtype()
        self.scaler = (
            torch.amp.GradScaler("cuda")
            if (self.device.type == "cuda" and self.amp_dtype == torch.float16)
            else None
        )

    def _split_router_param_group(self, groups: list[dict], scale: float) -> None:
        """Move `router` / `tag_prior_proj` into their own param group with a scaled LR.

        The threshold router decides admission with `z > b_e`, i.e. experts-per-token is a step
        function of the router weights. Measured with the main LR: one optimizer step changed the
        ept of the very same batch by 0.58 on average and by up to 2.0 in a single layer, which
        the (necessarily slow) `b_e` controller cannot follow - that is where the per-layer ept
        spray comes from. A slower router makes the threshold decision less jumpy without
        touching expert capacity.
        """
        router_ids = set()
        for layer in getattr(self.base_model.cortex, "layers", []):
            for p in layer.moe.router.parameters():
                router_ids.add(id(p))
            for p in layer.moe.tag_prior_proj.parameters():
                router_ids.add(id(p))
        if not router_ids:
            return
        router_params: list[torch.nn.Parameter] = []
        for grp in groups:
            keep, moved = [], []
            for p in grp["params"]:
                (moved if id(p) in router_ids else keep).append(p)
            grp["params"] = keep
            router_params.extend(moved)
        if not router_params:
            return
        groups.append(
            {"params": router_params, "lr": float(groups[0]["lr"]) * scale}
        )

    def _resolve_amp_dtype(self) -> torch.dtype | None:
        mode = (self.cfg.amp_mode or "auto").lower()
        if mode == "none":
            return None
        if self.device.type == "cpu":
            return torch.bfloat16 if (self.cfg.use_bfloat16 or mode == "bf16") else None
        if self.device.type == "cuda":
            if mode == "bf16":
                return torch.bfloat16
            if mode == "fp16":
                return torch.float16
            # auto on CUDA: prefer bf16 on Ampere+, fp16 on Turing/Volta (T4)
            is_bf16_ok = getattr(torch.cuda, "is_bf16_supported", lambda: False)()
            return torch.bfloat16 if is_bf16_ok else torch.float16
        return None

    def _lr_multiplier(self, step: int) -> float:
        if self.cfg.warmup_steps > 0 and step < self.cfg.warmup_steps:
            return float(step + 1) / float(self.cfg.warmup_steps)
        progress = (step - self.cfg.warmup_steps) / max(
            1, self.cfg.max_steps - self.cfg.warmup_steps
        )
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.cfg.min_lr_ratio + (1.0 - self.cfg.min_lr_ratio) * cosine

    @torch.no_grad()
    def _routing_stats(self) -> dict[str, float]:
        """HuesV2.1 router health, reported in every log line in threshold mode.

        `ept` = experts actually executed per token (the compute we really spend; the target
        is `--experts-per-token`). `cover` = fraction of tokens that at least one expert
        admitted; below 1.0 those tokens fell back to their single best expert. `cv` =
        coefficient of variation of the per-expert admission rates (0 = perfect balance).
        All three come from buffers, so this costs no extra host sync in the step loop.
        """
        layers = self.base_model.cortex.layers
        if not layers:
            return {}
        ept = sum(float(l.moe.last_experts_per_token) for l in layers) / len(layers)
        cover = sum(float(l.moe.last_token_coverage) for l in layers) / len(layers)
        rates = torch.stack([l.moe.expert_admit_rate_ema.detach() for l in layers])
        cv = float((rates.std(dim=1) / rates.mean(dim=1).clamp(min=1e-6)).mean())
        return {"experts_per_token": ept, "token_coverage": cover, "load_cv": cv}

    def _update_lr(self, step: int) -> float:
        mult = self._lr_multiplier(step)
        for grp, base_lr in zip(self.optimizer.param_groups, self.base_group_lrs):
            grp["lr"] = base_lr * mult
        return mult

    def save_optimizer_state(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: dict = {
            "optimizer_type": self.cfg.optimizer_type,
            "train_step": self.global_step,
            "optimizer_state": self.optimizer.state_dict(),
        }
        if self.scaler is not None:
            payload["scaler_state"] = self.scaler.state_dict()
        tmp_path = p.with_suffix(p.suffix + ".tmp")
        torch.save(payload, tmp_path)
        os.replace(tmp_path, p)

    def load_optimizer_state(self, path: str | Path) -> bool:
        p = Path(path)
        if p.exists():
            return self._load_state_payload(
                torch.load(p, map_location="cpu", weights_only=False), source=str(p)
            )
        # Fall back to the optimizer state embedded in the model checkpoint itself, so
        # pretrain -> SFT resumes keep APOLLO moments even when only <ckpt>.pt was copied.
        legacy = Path(f"{path}.opt.pt")
        if legacy.exists():
            return self._load_state_payload(
                torch.load(legacy, map_location="cpu", weights_only=False), source=str(legacy)
            )
        return False

    def _load_state_payload(self, payload: dict, source: str = "") -> bool:
        if not isinstance(payload, dict) or "optimizer_state" not in payload:
            return False
        if payload.get("optimizer_type") and payload["optimizer_type"] != self.cfg.optimizer_type:
            return False
        try:
            self.optimizer.load_state_dict(payload["optimizer_state"])
        except (ValueError, RuntimeError):
            return False

        # Ensure loaded optimizer state tensors match each parameter's current device
        for grp in self.optimizer.param_groups:
            for param in grp["params"]:
                st = self.optimizer.state.get(param)
                if not st:
                    continue
                for k, v in list(st.items()):
                    if isinstance(v, torch.Tensor) and v.device != param.device:
                        st[k] = v.to(param.device)

        if self.scaler is not None and "scaler_state" in payload:
            try:
                self.scaler.load_state_dict(payload["scaler_state"])
            except Exception:
                pass
        return True

    @staticmethod
    def _pretensorize(
        items: list[tuple[list[int] | torch.Tensor, torch.Tensor]],
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        out: list[tuple[torch.Tensor, torch.Tensor]] = []
        for ids, t in items:
            ids_t = ids.to(torch.int32) if isinstance(ids, torch.Tensor) else torch.tensor(ids, dtype=torch.int32)
            out.append((ids_t, t))
        return out

    @staticmethod
    def _collate_batch(
        items: list[tuple[list[int] | torch.Tensor, torch.Tensor]],
        pad_id: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        max_len = max(len(ids) for ids, _ in items)
        bsz = len(items)
        seq = torch.full((bsz, max_len), pad_id, dtype=torch.long)
        has_seq_tags = any(t.ndim == 2 for _, t in items)
        num_tags = items[0][1].shape[-1]

        if has_seq_tags:
            tags = torch.zeros((bsz, max_len - 1, num_tags), dtype=torch.float32)
            for i, (ids, t) in enumerate(items):
                ids_t = ids.long() if isinstance(ids, torch.Tensor) else torch.tensor(ids, dtype=torch.long)
                n = int(ids_t.numel())
                seq[i, :n] = ids_t
                n_x = max(0, min(max_len - 1, n - 1))
                if n_x > 0:
                    t_f = t.float() if t.dtype != torch.float32 else t
                    if t_f.ndim == 2:
                        tags[i, :n_x, :] = t_f[:n_x]
                    else:
                        tags[i, :n_x, :] = t_f.unsqueeze(0)
        else:
            tags = torch.stack([t.float() if t.dtype != torch.float32 else t for _, t in items], dim=0)
            for i, (ids, _) in enumerate(items):
                ids_t = ids.long() if isinstance(ids, torch.Tensor) else torch.tensor(ids, dtype=torch.long)
                seq[i, : int(ids_t.numel())] = ids_t

        if device.type != "cpu":
            seq = seq.to(device, non_blocking=True)
            tags = tags.to(device, non_blocking=True)
        return seq[:, :-1], seq[:, 1:], tags

    def _forward_step(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        tags: torch.Tensor,
        compute_mtp: bool,
        update_moe_bias: bool,
    ) -> dict:
        if self._is_hues_v2:
            return self.model(
                x,
                targets=y,
                tag_targets=tags,
                pad_id=self.pad_id,
                stem_loops=self.cfg.stem_loops,
                update_titans=False,
                # Accumulate routing counts into the window begin_bias_window() opened, so the
                # single post-backward apply_pending_bias_update() is what moves the router
                # bias/controller. (This used to be `and not self._defer_moe_bias`, i.e. always
                # False, which made every load-balancing update in real training a silent no-op.)
                update_moe_bias=update_moe_bias,
                compute_mtp=compute_mtp,
                grad_accum=self._meta_accum,
            )
        return self.model(x, targets=y, pad_id=self.pad_id)

    @torch.no_grad()
    def evaluate(
        self,
        val_samples: list[tuple[list[int] | torch.Tensor, torch.Tensor]],
        max_batches: int = 16,
    ) -> tuple[float, float]:
        if not val_samples:
            return 0.0, 1.0
        was_training = self.model.training
        self.model.eval()
        losses: list[float] = []

        bs = max(1, self.cfg.batch_size)
        for i in range(0, min(len(val_samples), max_batches * bs), bs):
            batch_items = val_samples[i : i + bs]
            x, y, tags = self._collate_batch(batch_items, self.pad_id, self.device)
            if self.amp_dtype is not None:
                with torch.amp.autocast(self.device.type, dtype=self.amp_dtype):
                    out = self._forward_step(
                        x, y, tags, compute_mtp=False, update_moe_bias=False
                    )
            else:
                out = self._forward_step(
                    x, y, tags, compute_mtp=False, update_moe_bias=False
                )
            losses.append(float(out["cortex_loss"].item()))

        if was_training:
            self.model.train()
        avg_loss = sum(losses) / max(1, len(losses))
        ppl = math.exp(min(20.0, avg_loss))
        return avg_loss, ppl

    def _save_all(self, checkpoint_path: str | Path, history: list[dict]) -> None:
        """Model + optimizer written together so a crash can never leave them out of sync."""
        opt_state = self.optimizer.state_dict() if self.cfg.save_optimizer else None
        scaler_state = self.scaler.state_dict() if (self.scaler is not None and opt_state) else None
        self.base_model.save_checkpoint(
            checkpoint_path,
            extra_meta={"train_step": self.global_step, "history_tail": history[-5:]},
            optimizer_state=opt_state,
            scaler_state=scaler_state,
            optimizer_type=self.cfg.optimizer_type,
        )

    def train(
        self,
        samples: list[tuple[list[int], torch.Tensor]],
        val_samples: list[tuple[list[int], torch.Tensor]] | None = None,
        checkpoint_path: str | Path | None = None,
        log_fn=None,
    ) -> dict:
        if not samples:
            raise ValueError("Cannot train on empty sample list")

        rng = random.Random(self.cfg.seed)
        if val_samples is None and len(samples) >= 5 and self.cfg.val_fraction > 0:
            shuffled = list(samples)
            rng.shuffle(shuffled)
            n_val = max(1, int(len(shuffled) * self.cfg.val_fraction))
            val_raw = shuffled[:n_val]
            train_raw = shuffled[n_val:]
        else:
            train_raw = list(samples)
            val_raw = list(val_samples) if val_samples else []

        if self.cfg.pack_sequences and len(train_raw) >= 8:
            packed = pack_training_samples(
                train_raw, seq_len=self.cfg.seq_len, seed=self.cfg.seed
            )
            # Ensure small packed pools expose every chunk at position 0 with varied neighbors
            extra_pass = 1
            while len(packed) < 32 and extra_pass < 6:
                packed.extend(
                    pack_training_samples(
                        train_raw, seq_len=self.cfg.seq_len, seed=self.cfg.seed + extra_pass
                    )
                )
                extra_pass += 1
            train_raw = packed

        train_data = self._pretensorize(train_raw)
        val_data = self._pretensorize(val_raw)
        del train_raw, val_raw

        if self.cfg.freeze_stem and self._is_hues_v2:
            for p in self.base_model.stem.parameters():
                p.requires_grad_(False)

        initial_val_loss, initial_val_ppl = (
            self.evaluate(val_data) if val_data else (None, None)
        )
        if log_fn is not None and initial_val_loss is not None:
            log_fn(
                {
                    "step": 0,
                    "loss": initial_val_loss,
                    "cortex_loss": initial_val_loss,
                    "router_entropy": 0.0,
                    "val_loss": initial_val_loss,
                    "val_ppl": initial_val_ppl,
                }
            )

        self.model.train()
        history: list[dict] = []
        tokens_seen = 0
        t_start = time.perf_counter()
        mtp_every = max(1, self.cfg.mtp_every)

        stem_warm_freezed = False
        if (
            self.cfg.freeze_stem_batches > 0
            and self._is_hues_v2
            and not self.cfg.freeze_stem
        ):
            for p in self.base_model.stem.parameters():
                p.requires_grad_(False)
            stem_warm_freezed = True

        try:
            for step in range(self.cfg.max_steps):
                if stem_warm_freezed and step >= self.cfg.freeze_stem_batches:
                    for p in self.base_model.stem.parameters():
                        p.requires_grad_(True)
                    stem_warm_freezed = False
                    if log_fn is not None:
                        log_fn(
                            {
                                "step": self.global_step,
                                "loss": history[-1]["loss"] if history else 0.0,
                                "cortex_loss": history[-1]["cortex_loss"] if history else 0.0,
                                "router_entropy": 0.0,
                                "note": "stem unfrozen",
                            }
                        )
                if (
                    self.cfg.max_seconds > 0
                    and step > 0
                    and (time.perf_counter() - t_start) >= self.cfg.max_seconds
                ):
                    break

                self._update_lr(step)
                self.optimizer.zero_grad()

                accum = max(1, self.cfg.grad_accum_steps)
                step_loss = 0.0
                step_cortex = 0.0
                step_entropy = 0.0
                step_loss_t = None
                step_cortex_t = None
                step_entropy_t = None
                do_mtp = (step % mtp_every == 0)

                if self._is_hues_v2 and self._defer_moe_bias:
                    warm = int(getattr(self.cfg, "gate_warmup_steps", 0) or 0)
                    self.base_model.cortex.begin_bias_window(
                        calibrate=warm > 0 and self.global_step < warm
                    )
                for _ in range(accum):
                    batch_items = [
                        train_data[rng.randrange(len(train_data))]
                        for _ in range(max(1, self.cfg.batch_size))
                    ]
                    mb = int(self.cfg.micro_batch_size or 0)
                    slices = (
                        [batch_items[i : i + mb] for i in range(0, len(batch_items), mb)]
                        if 0 < mb < len(batch_items)
                        else [batch_items]
                    )
                    n_slices = len(slices)
                    self._meta_accum = accum * n_slices
                    for sub_items in slices:
                        x, y, tags = self._collate_batch(sub_items, self.pad_id, self.device)
                        tokens_seen += int((y != self.pad_id).sum().item())

                        if self.amp_dtype is not None:
                            with torch.amp.autocast(self.device.type, dtype=self.amp_dtype):
                                out = self._forward_step(
                                    x,
                                    y,
                                    tags,
                                    compute_mtp=do_mtp,
                                    update_moe_bias=True,
                                )
                                loss = out["loss"] / (accum * n_slices)
                        else:
                            out = self._forward_step(
                                x,
                                y,
                                tags,
                                compute_mtp=do_mtp,
                                update_moe_bias=True,
                            )
                            loss = out["loss"] / (accum * n_slices)

                        if self.scaler is not None:
                            self.scaler.scale(loss).backward()
                        else:
                            loss.backward()

                        # Accumulate as 0-dim tensors and sync once per step (not once per
                        # sub-batch): each float(...) on CUDA is a full device sync.
                        cur_loss_t = out["loss"].detach() / (accum * n_slices)
                        cur_cortex_t = out["cortex_loss"].detach() / (accum * n_slices)
                        step_loss_t = (
                            cur_loss_t if step_loss_t is None else step_loss_t + cur_loss_t
                        )
                        step_cortex_t = (
                            cur_cortex_t if step_cortex_t is None else step_cortex_t + cur_cortex_t
                        )
                        ent_val = out.get("router_entropy_t", None)
                        if ent_val is None:
                            ent_val = out.get("router_entropy", 0.0)
                        if not torch.is_tensor(ent_val):
                            ent_val = out["loss"].new_tensor(float(ent_val))
                        ent_val = ent_val.detach() / (accum * n_slices)
                        step_entropy_t = (
                            ent_val if step_entropy_t is None else step_entropy_t + ent_val
                        )


                trainable = [p for p in self.base_model.parameters() if p.requires_grad]
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                    clip_grad_norm_safe(trainable, max_norm=1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    clip_grad_norm_safe(trainable, max_norm=1.0)
                    self.optimizer.step()
                # Router balancing moves by one bias_lr step per optimizer step, not per
                # micro-batch, so accumulation and micro-batching stay mathematically equal.
                if self._is_hues_v2:
                    # _meta_accum was set to accum * n_slices for this step's layout.
                    self.base_model.cortex._pending_grad_accum = self._meta_accum
                    self.base_model.apply_pending_bias_update()

                if step_loss_t is not None:
                    step_loss = float(step_loss_t.item())
                    step_cortex = float(step_cortex_t.item())
                    step_entropy = float(step_entropy_t.item())

                self.global_step += 1

                rec = {
                    "step": self.global_step,
                    "loss": step_loss,
                    "cortex_loss": step_cortex,
                    "router_entropy": step_entropy,
                }
                if self._is_hues_v2 and self.base_model.cfg.moe_routing != "topk_softmax":
                    rec.update(self._routing_stats())



                time_limit_hit = (
                    self.cfg.max_seconds > 0
                    and (time.perf_counter() - t_start) >= self.cfg.max_seconds
                )
                is_last = step == self.cfg.max_steps - 1 or time_limit_hit
                if (
                    self.cfg.eval_interval > 0
                    and (self.global_step % self.cfg.eval_interval == 0 or is_last)
                    and val_data
                ):
                    val_loss, val_ppl = self.evaluate(val_data)
                    rec["val_loss"] = val_loss
                    rec["val_ppl"] = val_ppl

                history.append(rec)
                log_iv = max(1, self.cfg.log_interval)
                if log_fn is not None and (
                    step == 0
                    or "val_loss" in rec
                    or (step + 1) % log_iv == 0
                ):
                    log_fn(rec)

                if (
                    checkpoint_path is not None
                    and self.cfg.save_interval > 0
                    and self.global_step % self.cfg.save_interval == 0
                ):
                    self._save_all(checkpoint_path, history)

                if time_limit_hit:
                    break

            if checkpoint_path is not None:
                self._save_all(checkpoint_path, history)

            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            elapsed = max(1e-6, time.perf_counter() - t_start)
            return {
                "steps": self.global_step,
                "elapsed_sec": elapsed,
                "tokens_seen": tokens_seen,
                "tokens_per_sec": tokens_seen / elapsed,
                "initial_loss": history[0]["loss"] if history else 0.0,
                "final_loss": history[-1]["loss"] if history else 0.0,
                "initial_val_loss": initial_val_loss,
                "initial_val_ppl": initial_val_ppl,
                "final_val_loss": history[-1].get("val_loss") if history else None,
                "final_val_ppl": history[-1].get("val_ppl") if history else None,
                "history": history,
            }
        finally:
            if stem_warm_freezed and self._is_hues_v2:
                for p in self.base_model.stem.parameters():
                    p.requires_grad_(True)
            if self.cfg.freeze_stem and self._is_hues_v2:
                for p in self.base_model.stem.parameters():
                    p.requires_grad_(True)
