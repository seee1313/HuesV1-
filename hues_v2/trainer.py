"""Memory-efficient training pipeline for HuesV2 (APOLLO + Nested LR + Cosine schedule)."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time

import torch

from .apollo import ApolloOptimizer
from .model import HuesV2Model
from .sleep import build_nested_param_groups
from .tags import infer_tags_from_text, tags_to_multihot
from .tokenizer import ByteBPETokenizer


@dataclass
class TrainConfig:
    max_steps: int = 100
    batch_size: int = 2
    grad_accum_steps: int = 1
    seq_len: int = 256
    lr: float = 1e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 10
    apollo_rank: int = 16
    freeze_stem: bool = False
    nested_lr: bool = False
    use_bfloat16: bool = False
    eval_interval: int = 25
    save_interval: int = 50
    log_interval: int = 5
    val_fraction: float = 0.1
    seed: int = 42


def load_training_samples(
    corpus_path: str | Path,
    tokenizer: ByteBPETokenizer,
    num_tags: int,
    seq_len: int = 256,
    max_chunks: int | None = None,
) -> list[tuple[list[int], torch.Tensor]]:
    """
    Load JSONL (from prepare-huesos) or plain text file into tokenized chunks + anchor tags.
    """
    p = Path(corpus_path)
    if not p.exists():
        raise FileNotFoundError(f"Corpus file not found: {corpus_path}")

    samples: list[tuple[list[int], torch.Tensor]] = []
    with p.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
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
                        return samples
            if max_chunks is not None and len(samples) >= max_chunks:
                return samples
    return samples


class HuesV2Trainer:
    """Streaming trainer for Stem + Cortex with APOLLO optimizer & validation PPL tracking."""

    def __init__(
        self,
        model: HuesV2Model,
        cfg: TrainConfig,
        pad_id: int = 0,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.pad_id = pad_id
        self.global_step = 0

        if cfg.nested_lr or cfg.freeze_stem:
            groups = build_nested_param_groups(
                self.model,
                base_lr=cfg.lr,
                freeze_stem=cfg.freeze_stem,
            )
        else:
            groups = [
                {
                    "params": [p for p in self.model.parameters() if p.requires_grad],
                    "lr": cfg.lr,
                }
            ]
        self.base_group_lrs = [g["lr"] for g in groups]
        self.optimizer = ApolloOptimizer(groups, lr=cfg.lr, rank=cfg.apollo_rank)

    def _lr_multiplier(self, step: int) -> float:
        if self.cfg.warmup_steps > 0 and step < self.cfg.warmup_steps:
            return float(step + 1) / float(self.cfg.warmup_steps)
        progress = (step - self.cfg.warmup_steps) / max(
            1, self.cfg.max_steps - self.cfg.warmup_steps
        )
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.cfg.min_lr_ratio + (1.0 - self.cfg.min_lr_ratio) * cosine

    def _update_lr(self, step: int) -> float:
        mult = self._lr_multiplier(step)
        for grp, base_lr in zip(self.optimizer.param_groups, self.base_group_lrs):
            grp["lr"] = base_lr * mult
        return mult

    @staticmethod
    def _collate_batch(
        items: list[tuple[list[int], torch.Tensor]],
        pad_id: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        max_len = max(len(ids) for ids, _ in items)
        bsz = len(items)
        seq = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        tags = torch.stack([t for _, t in items], dim=0).to(device=device)
        for i, (ids, _) in enumerate(items):
            seq[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        return seq[:, :-1], seq[:, 1:], tags

    @torch.no_grad()
    def evaluate(
        self,
        val_samples: list[tuple[list[int], torch.Tensor]],
        max_batches: int = 16,
    ) -> tuple[float, float]:
        if not val_samples:
            return 0.0, 1.0
        was_training = self.model.training
        self.model.eval()
        device = next(self.model.parameters()).device
        losses: list[float] = []

        bs = max(1, self.cfg.batch_size)
        for i in range(0, min(len(val_samples), max_batches * bs), bs):
            batch_items = val_samples[i : i + bs]
            x, y, tags = self._collate_batch(batch_items, self.pad_id, device)
            out = self.model(
                x,
                targets=y,
                tag_targets=tags,
                pad_id=self.pad_id,
                update_titans=False,
                update_moe_bias=False,
            )
            losses.append(float(out["cortex_loss"].item()))

        if was_training:
            self.model.train()
        avg_loss = sum(losses) / max(1, len(losses))
        ppl = math.exp(min(20.0, avg_loss))
        return avg_loss, ppl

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
            val_data = shuffled[:n_val]
            train_data = shuffled[n_val:]
        else:
            train_data = list(samples)
            val_data = list(val_samples) if val_samples else []

        device = next(self.model.parameters()).device
        if self.cfg.freeze_stem:
            for p in self.model.stem.parameters():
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

        try:
            for step in range(self.cfg.max_steps):
                self._update_lr(step)
                self.optimizer.zero_grad()

                accum = max(1, self.cfg.grad_accum_steps)
                step_loss = 0.0
                step_cortex = 0.0
                step_entropy = 0.0

                for _ in range(accum):
                    batch_items = [
                        train_data[rng.randrange(len(train_data))]
                        for _ in range(max(1, self.cfg.batch_size))
                    ]
                    x, y, tags = self._collate_batch(batch_items, self.pad_id, device)
                    tokens_seen += int((y != self.pad_id).sum().item())

                    if self.cfg.use_bfloat16 and device.type == "cpu":
                        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                            out = self.model(
                                x,
                                targets=y,
                                tag_targets=tags,
                                pad_id=self.pad_id,
                                update_titans=False,
                                update_moe_bias=True,
                            )
                            loss = out["loss"] / accum
                    else:
                        out = self.model(
                            x,
                            targets=y,
                            tag_targets=tags,
                            pad_id=self.pad_id,
                            update_titans=False,
                            update_moe_bias=True,
                        )
                        loss = out["loss"] / accum

                    loss.backward()
                    step_loss += float(out["loss"].item()) / accum
                    step_cortex += float(out["cortex_loss"].item()) / accum
                    step_entropy += float(out["router_entropy"]) / accum

                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.requires_grad],
                    max_norm=1.0,
                )
                self.optimizer.step()
                self.global_step += 1

                rec = {
                    "step": self.global_step,
                    "loss": step_loss,
                    "cortex_loss": step_cortex,
                    "router_entropy": step_entropy,
                }

                if (
                    self.cfg.eval_interval > 0
                    and (self.global_step % self.cfg.eval_interval == 0 or step == self.cfg.max_steps - 1)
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
                    self.model.save_checkpoint(
                        checkpoint_path,
                        extra_meta={"train_step": self.global_step, "history_tail": history[-5:]},
                    )

            if checkpoint_path is not None:
                self.model.save_checkpoint(
                    checkpoint_path,
                    extra_meta={"train_step": self.global_step, "history_tail": history[-5:]},
                )

            elapsed = max(1e-6, time.perf_counter() - t_start)
            return {
                "steps": self.global_step,
                "tokens_seen": tokens_seen,
                "tokens_per_sec": tokens_seen / elapsed,
                "initial_loss": history[0]["loss"],
                "final_loss": history[-1]["loss"],
                "initial_val_loss": initial_val_loss,
                "initial_val_ppl": initial_val_ppl,
                "final_val_loss": history[-1].get("val_loss"),
                "final_val_ppl": history[-1].get("val_ppl"),
                "history": history,
            }
        finally:
            if self.cfg.freeze_stem:
                for p in self.model.stem.parameters():
                    p.requires_grad_(True)
