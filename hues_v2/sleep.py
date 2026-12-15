"""3-Phase Sleep Consolidation (Nested Learning + Titans Surprise + Replay + Eval Gate + Growth)."""

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import sqlite3
import struct
import time
import zlib

import torch
import torch.nn.functional as F

from .apollo import ApolloOptimizer, clip_grad_norm_safe
from .elastic import propose_transfer
from .model import HuesV2Model
from .moe import ROUTING_TOPP
from .titans import TitansState


@dataclass
class SleepReport:
    sleep_index: int
    kept_episodes: int
    dropped_water: int
    dropped_noise: int
    dedup_merged: int
    pre_eval_loss: float | None
    post_eval_loss: float | None
    rolled_back: bool
    train_loss_before: float
    train_loss_after: float
    experts_grown: int
    engram_slots_added: int
    total_params_before: int
    total_params_after: int


class EpisodeArchive:
    """SQLite + zlib compressed episodic memory store with cosine deduplication."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sha256 TEXT UNIQUE NOT NULL,
                text_zlib BLOB NOT NULL,
                token_ids_zlib BLOB NOT NULL,
                embed BLOB NOT NULL,
                embed_dim INTEGER NOT NULL,
                surprise REAL NOT NULL,
                importance INTEGER NOT NULL DEFAULT 1,
                created_at REAL NOT NULL,
                tok_sig TEXT NOT NULL DEFAULT ''
            )
            """
        )
        cols = {
            row[1]
            for row in self.conn.execute("PRAGMA table_info(episodes)").fetchall()
        }
        if "tok_sig" not in cols:
            self.conn.execute(
                "ALTER TABLE episodes ADD COLUMN tok_sig TEXT NOT NULL DEFAULT ''"
            )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    @staticmethod
    def _pack_vec(vec: torch.Tensor) -> bytes:
        v = F.normalize(vec.detach().float().cpu().flatten(), dim=0)
        vals = v.tolist()
        return struct.pack(f"<{len(vals)}f", *vals)

    @staticmethod
    def _unpack_vec(blob: bytes, dim: int) -> torch.Tensor:
        vals = struct.unpack(f"<{dim}f", blob)
        return torch.tensor(vals, dtype=torch.float32)

    @staticmethod
    def _pack_ids(token_ids: list[int]) -> bytes:
        raw = struct.pack(f"<{len(token_ids)}I", *(int(x) for x in token_ids))
        return zlib.compress(raw, level=6)

    @staticmethod
    def _unpack_ids(blob: bytes) -> list[int]:
        raw = zlib.decompress(blob)
        count = len(raw) // 4
        return list(struct.unpack(f"<{count}I", raw))

    def count(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) FROM episodes").fetchone()
        return int(row[0]) if row else 0

    def add_or_dedup(
        self,
        text: str,
        token_ids: list[int],
        embedding: torch.Tensor,
        surprise: float,
        dedup_threshold: float = 0.90,
        tok_sig: str = "",
    ) -> tuple[bool, int]:
        """
        Insert episode compressed with zlib or merge if cosine similarity >= threshold.
        Returns (inserted_new: bool, episode_id: int).
        """
        sha_input = f"{tok_sig}\x00{text}" if tok_sig else text
        sha = hashlib.sha256(sha_input.encode("utf-8")).hexdigest()
        existing = self.conn.execute(
            "SELECT id FROM episodes WHERE sha256 = ?", (sha,)
        ).fetchone()
        if existing is not None:
            ep_id = int(existing[0])
            self.conn.execute(
                "UPDATE episodes SET importance = importance + 1 WHERE id = ?",
                (ep_id,),
            )
            self.conn.commit()
            return False, ep_id

        q_vec = F.normalize(embedding.detach().float().cpu().flatten(), dim=0)
        q_dim = int(q_vec.numel())

        # Check semantic similarity against recent/important entries from the same tokenizer space
        if tok_sig:
            rows = self.conn.execute(
                "SELECT id, embed, embed_dim FROM episodes WHERE embed_dim = ? AND tok_sig = ? ORDER BY importance DESC, id DESC LIMIT 512",
                (q_dim, tok_sig),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT id, embed, embed_dim FROM episodes WHERE embed_dim = ? ORDER BY importance DESC, id DESC LIMIT 512",
                (q_dim,),
            ).fetchall()
        for ep_id, blob, dim in rows:
            stored_vec = self._unpack_vec(blob, dim)
            sim = float(torch.dot(q_vec, stored_vec).item())
            if sim >= dedup_threshold:
                self.conn.execute(
                    "UPDATE episodes SET importance = importance + 1, surprise = MAX(surprise, ?) WHERE id = ?",
                    (float(surprise), int(ep_id)),
                )
                self.conn.commit()
                return False, int(ep_id)

        cur = self.conn.execute(
            """
            INSERT INTO episodes (sha256, text_zlib, token_ids_zlib, embed, embed_dim, surprise, importance, created_at, tok_sig)
            VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
            """,
            (
                sha,
                zlib.compress(text.encode("utf-8"), level=6),
                self._pack_ids(token_ids),
                self._pack_vec(q_vec),
                q_dim,
                float(surprise),
                time.time(),
                tok_sig,
            ),
        )
        self.conn.commit()
        return True, int(cur.lastrowid)

    def sample_replay(
        self,
        k: int,
        tok_sig: str | None = None,
        max_vocab_size: int | None = None,
    ) -> list[list[int]]:
        if k <= 0:
            return []
        fetch_lim = k * 4 if max_vocab_size is not None else k
        if tok_sig:
            rows = self.conn.execute(
                "SELECT token_ids_zlib FROM episodes WHERE tok_sig = ? ORDER BY importance DESC, RANDOM() LIMIT ?",
                (tok_sig, fetch_lim),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT token_ids_zlib FROM episodes ORDER BY importance DESC, RANDOM() LIMIT ?",
                (fetch_lim,),
            ).fetchall()
        out: list[list[int]] = []
        for (blob,) in rows:
            ids = self._unpack_ids(blob)
            if not ids:
                continue
            if max_vocab_size is not None and any(
                t < 0 or t >= max_vocab_size for t in ids
            ):
                continue
            out.append(ids)
            if len(out) >= k:
                break
        return out

    def retrieve_similar(
        self,
        query_embedding: torch.Tensor,
        top_k: int = 4,
        tok_sig: str | None = None,
    ) -> list[tuple[float, str]]:
        q_vec = F.normalize(query_embedding.detach().float().cpu().flatten(), dim=0)
        q_dim = int(q_vec.numel())
        if tok_sig:
            rows = self.conn.execute(
                "SELECT text_zlib, embed, embed_dim FROM episodes WHERE embed_dim = ? AND tok_sig = ?",
                (q_dim, tok_sig),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT text_zlib, embed, embed_dim FROM episodes WHERE embed_dim = ?",
                (q_dim,),
            ).fetchall()
        scored: list[tuple[float, str]] = []
        for t_blob, e_blob, dim in rows:
            sim = float(torch.dot(q_vec, self._unpack_vec(e_blob, dim)).item())
            text = zlib.decompress(t_blob).decode("utf-8", errors="replace")
            scored.append((sim, text))
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[:top_k]


def build_nested_param_groups(
    model: HuesV2Model,
    base_lr: float = 5e-4,
    freeze_stem: bool = True,
) -> list[dict]:
    """
    Nested Learning / Hope multi-timescale learning rates:
    - Slow: Brainstem + Cortex Attention (frozen or 0.1x LR)
    - Medium: Shared Experts + Routed MoE + Engram + Embeddings (0.5x LR)
    - Fast: Titans LTM (1.0x LR)
    """
    slow_params = []
    medium_params = []
    fast_params = []

    for name, p in model.named_parameters():
        if name.startswith("stem."):
            if freeze_stem:
                continue
            if p.requires_grad:
                slow_params.append(p)
        elif not p.requires_grad:
            continue
        elif ".attn." in name or ".attn_norm." in name:
            slow_params.append(p)
        elif ".titans." in name:
            fast_params.append(p)
        else:
            medium_params.append(p)

    groups = []
    if slow_params:
        groups.append({"params": slow_params, "lr": base_lr * 0.1})
    if medium_params:
        groups.append({"params": medium_params, "lr": base_lr * 0.5})
    if fast_params:
        groups.append({"params": fast_params, "lr": base_lr})
    return groups


@torch.no_grad()
def run_elastic_phase(
    model: HuesV2Model,
    optimizer: torch.optim.Optimizer,
    calibration: torch.Tensor,
    validation: dict[str, torch.Tensor],
    operation: str,
    *,
    tolerance: float = 0.005,
    random_seed: int | None = None,
) -> dict:
    """Optional fixed-budget phase *after* replay, not part of ordinary chat.

    Rows include the next-token targets. Supply independent padded validation
    rows for each seen domain. This transaction does no optimizer step or
    Titans update. It can therefore reject a topology without copying the
    model, throwing away the preceding replay or resetting optimizer moments.
    """
    layers = [layer.moe for layer in model.cortex.layers]
    if any(m.routing != ROUTING_TOPP for m in layers):
        raise ValueError("Elastic transfers require top_p")
    if model.cortex._pending_counts is not None:
        raise ValueError("Finish the optimizer step before changing topology")
    if not validation or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Need held-out domains and a finite non-negative tolerance")

    def examples(rows: torch.Tensor) -> set[tuple[int, ...]]:
        if rows.ndim != 2 or not len(rows):
            raise ValueError("Expected nonempty batches of next-token examples")
        # This catches accidental reuse (including different padding lengths).
        # Splitting by source before tokenization is still the caller's job.
        result = set()
        for row in rows.tolist():
            stop = row.index(0) if 0 in row else len(row)
            if stop < 2 or any(row[stop:]):
                raise ValueError("Expected right-padded next-token examples")
            result.add(tuple(row[:stop]))
        return result

    trained = examples(calibration)
    if any(trained.intersection(examples(rows)) for rows in validation.values()):
        raise ValueError("Validation must be disjoint from calibration")

    def scores() -> dict[str, float]:
        result = {}
        for name, rows in validation.items():
            out = model(rows[:, :-1], targets=rows[:, 1:], update_moe_bias=False, compute_mtp=False)
            result[name] = float(out["cortex_loss"])
        return result

    report = {"operation": operation, "accepted": False, "before": [len(m.experts) for m in layers]}
    # Evaluation updates diagnostics even in eval mode. Restore them as well.
    diagnostics = [
        (
            m.last_experts_per_token,
            m.last_token_coverage,
            m.last_n_tokens,
            m.aux_entropy,
            m.aux_difficulty_loss,
        )
        for m in layers
    ]
    original = {}
    was_training = model.training
    model.eval()
    try:
        candidate = propose_transfer(model, calibration, operation, random_seed)
        if candidate is None:
            return {**report, "reason": "insufficient traffic or available slots"}
        report.update(candidate.details)
        before = scores()
        for idx, (bank, mapping) in candidate.edits.items():
            mapping.validate(len(bank))
            moe = layers[idx]
            original[idx] = (moe.experts, moe.expert_map)
            moe.experts, moe.expert_map = bank, mapping
        after = scores()
        if not all(math.isfinite(x) for x in (*before.values(), *after.values())):
            return {**report, "reason": "non-finite validation loss"}
        report.update(gate_before=before, gate_after=after)
        if any(after[d] > before[d] + tolerance for d in validation):
            return {**report, "reason": "validation veto"}

        # Commit only now. Keep group membership and canonical model order
        # for optimizer checkpoint reloads, including a frozen stem. Reset only
        # the new FFN and the refitted down projection, never the whole model.
        groups = optimizer.param_groups
        owner = {p: i for i, group in enumerate(groups) for p in group["params"]}
        for old, new in candidate.replacements.items():
            if old not in owner or old.shape != new.shape:
                raise ValueError("Expected optimized, equal-width routed experts")
            owner[new] = owner.pop(old)
        ordered = [[] for _ in groups]
        for param in model.parameters():
            if param in owner:
                ordered[owner[param]].append(param)
        if sum(map(len, ordered)) != len(owner):
            raise ValueError("Optimizer does not match the proposed model")
        for group, params in zip(groups, ordered, strict=True):
            group["params"] = params
        for old in candidate.replacements:
            optimizer.state.pop(old, None)
        report.update(accepted=True, after=[len(m.experts) for m in layers])
        return report
    finally:
        if not report["accepted"]:
            for idx, (bank, mapping) in original.items():
                layers[idx].experts, layers[idx].expert_map = bank, mapping
        for moe, stats in zip(layers, diagnostics, strict=True):
            (
                moe.last_experts_per_token,
                moe.last_token_coverage,
                moe.last_n_tokens,
                moe.aux_entropy,
                moe.aux_difficulty_loss,
            ) = stats
        model.train(was_training)


class SleepConsolidator:
    """
    Orchestrates transactional 3-phase continual learning when working context fills up.
    """

    def __init__(
        self,
        model: HuesV2Model,
        archive: EpisodeArchive | None = None,
        base_lr: float = 5e-4,
        freeze_stem: bool = True,
        min_surprise: float = 0.20,
        max_surprise: float = 25.0,
        eval_tolerance: float = 0.05,
        growth_surprise_threshold: float = 3.5,
        max_experts_per_layer: int = 64,
        engram_growth_slots: int = 8192,
        apollo_rank: int = 16,
        tok_sig: str = "",
    ) -> None:
        self.model = model
        self.archive = archive if archive is not None else EpisodeArchive(":memory:")
        self.base_lr = base_lr
        self.freeze_stem = freeze_stem
        self.min_surprise = min_surprise
        self.max_surprise = max_surprise
        self.eval_tolerance = eval_tolerance
        self.growth_surprise_threshold = growth_surprise_threshold
        self.max_experts_per_layer = max_experts_per_layer
        self.engram_growth_slots = engram_growth_slots
        self.apollo_rank = apollo_rank
        self.tok_sig = tok_sig

        self.sleep_count = 0
        self.optimizer = self._build_optimizer()
        self.titans_states: dict[int, TitansState] = self.model.cortex.init_titans_states()

    def _build_optimizer(self) -> ApolloOptimizer:
        groups = build_nested_param_groups(
            self.model, base_lr=self.base_lr, freeze_stem=self.freeze_stem
        )
        return ApolloOptimizer(groups, lr=self.base_lr, rank=self.apollo_rank)

    def _sanitize_ids(self, token_ids: list[int]) -> list[int] | None:
        vocab_sz = int(self.model.cfg.vocab_size)
        max_seq = int(self.model.cfg.max_seq_len)
        clipped = token_ids[:max_seq]
        if len(clipped) < 2 or any(int(t) < 0 or int(t) >= vocab_sz for t in clipped):
            return None
        return [int(t) for t in clipped]

    @torch.no_grad()
    def _compute_loss_and_embed(
        self, token_ids: list[int], device: torch.device
    ) -> tuple[float, torch.Tensor, torch.Tensor]:
        safe_ids = self._sanitize_ids(token_ids)
        if safe_ids is None:
            return 0.0, torch.zeros(self.model.cfg.d_emb), torch.empty(0)
        seq = torch.tensor([safe_ids], dtype=torch.long, device=device)
        x = seq[:, :-1]
        y = seq[:, 1:]
        was_training = self.model.training
        self.model.eval()
        out = self.model(x, targets=y, update_titans=False, update_moe_bias=False)
        if was_training:
            self.model.train()
        loss_val = float(out["cortex_loss"].item())
        assoc_vec = out["assoc_query"][:, -1, :].squeeze(0).detach().cpu()
        hidden_sample = out["hidden"].reshape(-1, self.model.cfg.d_cortex).detach().cpu()
        return loss_val, assoc_vec, hidden_sample

    @torch.no_grad()
    def evaluate_validation(
        self, eval_sequences: list[list[int]] | None, device: torch.device
    ) -> float | None:
        if not eval_sequences:
            return None
        was_training = self.model.training
        self.model.eval()
        losses: list[float] = []
        for ids in eval_sequences:
            safe_ids = self._sanitize_ids(ids)
            if safe_ids is None:
                continue
            seq = torch.tensor([safe_ids], dtype=torch.long, device=device)
            out = self.model(
                seq[:, :-1],
                targets=seq[:, 1:],
                update_titans=False,
                update_moe_bias=False,
            )
            losses.append(float(out["cortex_loss"].item()))
        if was_training:
            self.model.train()
        return (sum(losses) / len(losses)) if losses else None

    def run_sleep_cycle(
        self,
        episodes: list[tuple[str, list[int]]],
        eval_sequences: list[list[int]] | None = None,
        steps_per_cycle: int = 4,
        batch_size: int = 2,
        allow_growth: bool = True,
    ) -> SleepReport:
        """
        Execute transactional 3-phase consolidation:
        Phase 1: Surprise-weighted replay transfer (50% new / 50% archive) with APOLLO.
        Phase 2: Curation (water/noise filtering, cosine dedup) + Eval Gate rollback.
        Phase 3: SSD/SQLite archival + thresholded Residual SVD / Engram growth.
        """
        self.sleep_count += 1
        device = next(self.model.parameters()).device
        params_before = sum(p.numel() for p in self.model.parameters())

        # Snapshot before sleep for transactional rollback
        snapshot = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        titans_snapshot = {k: v.clone() for k, v in self.titans_states.items()}
        pre_eval = self.evaluate_validation(eval_sequences, device)

        # Evaluate raw surprise of incoming episodes
        scored_new: list[tuple[str, list[int], float, torch.Tensor, torch.Tensor]] = []
        dropped_water = 0
        dropped_noise = 0

        for text, ids in episodes:
            safe_ids = self._sanitize_ids(ids)
            if safe_ids is None or len(safe_ids) < 3:
                if ids and len(ids) >= 3:
                    dropped_noise += 1
                else:
                    dropped_water += 1
                continue
            loss_val, emb_vec, hidden_sample = self._compute_loss_and_embed(safe_ids, device)
            if not math.isfinite(loss_val) or loss_val > self.max_surprise:
                dropped_noise += 1
                continue
            if loss_val < self.min_surprise:
                dropped_water += 1
                continue
            scored_new.append((text, safe_ids, loss_val, emb_vec, hidden_sample))

        train_loss_before = (
            sum(item[2] for item in scored_new) / len(scored_new)
            if scored_new
            else 0.0
        )

        # Phase 1: Transfer with 50/50 Replay Mix
        if scored_new:
            vocab_sz = int(self.model.cfg.vocab_size)
            replay_ids = self.archive.sample_replay(
                k=max(1, len(scored_new)),
                tok_sig=self.tok_sig or None,
                max_vocab_size=vocab_sz,
            )
            train_pool: list[list[int]] = [item[1] for item in scored_new]
            for r_seq in replay_ids:
                safe_r = self._sanitize_ids(r_seq)
                if safe_r is not None:
                    train_pool.append(safe_r)
            self.model.train()

            stem_prev_grad = {
                name: p.requires_grad
                for name, p in self.model.named_parameters()
                if name.startswith("stem.")
            }
            if self.freeze_stem:
                for p in self.model.stem.parameters():
                    p.requires_grad_(False)

            try:
                for step_i in range(max(1, steps_per_cycle)):
                    # Mini-batch round-robin sampling
                    start = (step_i * batch_size) % len(train_pool)
                    batch_seqs = [
                        train_pool[(start + j) % len(train_pool)]
                        for j in range(min(batch_size, len(train_pool)))
                    ]
                    batch_max = max(len(s) for s in batch_seqs)
                    padded = torch.zeros(
                        (len(batch_seqs), batch_max), dtype=torch.long, device=device
                    )
                    for b_i, s in enumerate(batch_seqs):
                        padded[b_i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)

                    # Trim trailing all-pad columns
                    nz = (padded != 0).any(dim=0).nonzero()
                    if nz.numel() == 0:
                        continue
                    valid_cols = int(nz[-1].item()) + 1
                    padded = padded[:, :valid_cols]
                    if padded.shape[1] < 2:
                        continue

                    self.optimizer.zero_grad()
                    # Open the deferred routing window: without it the replay steps asked the
                    # cortex to accumulate counts that no window was collecting, so sleep never
                    # touched the load-balancing bias either.
                    self.model.cortex.begin_bias_window()
                    out = self.model(
                        padded[:, :-1],
                        targets=padded[:, 1:],
                        pad_id=0,
                        titans_states=self.titans_states,
                        update_titans=True,
                        update_moe_bias=True,
                    )
                    if out["titans_states"] is not None:
                        self.titans_states = out["titans_states"]
                    out["loss"].backward()
                    clip_grad_norm_safe(
                        [p for p in self.model.parameters() if p.requires_grad],
                        max_norm=1.0,
                    )
                    self.optimizer.step()
                    self.model.apply_pending_bias_update()
            finally:
                if self.freeze_stem:
                    for name, p in self.model.named_parameters():
                        if name in stem_prev_grad:
                            p.requires_grad_(stem_prev_grad[name])

        # Re-evaluate post-sleep loss on incoming items + Eval Gate
        post_losses = []
        residual_chunks = []
        for _, ids, _, _, _ in scored_new:
            l_after, _, h_after = self._compute_loss_and_embed(ids, device)
            post_losses.append(l_after)
            if h_after.numel() > 0:
                residual_chunks.append(h_after)

        train_loss_after = sum(post_losses) / len(post_losses) if post_losses else 0.0
        post_eval = self.evaluate_validation(eval_sequences, device)

        rolled_back = False
        if (
            pre_eval is not None
            and post_eval is not None
            and post_eval > pre_eval + self.eval_tolerance
        ):
            self.model.load_state_dict(snapshot, strict=True)
            self.titans_states = titans_snapshot
            rolled_back = True

        # Phase 2 & 3: Archive curated episodes & thresholded growth
        kept_episodes = 0
        dedup_merged = 0
        for text, ids, l_val, emb_vec, _ in scored_new:
            inserted, _ = self.archive.add_or_dedup(
                text, ids, emb_vec, surprise=l_val, tok_sig=self.tok_sig
            )
            if inserted:
                kept_episodes += 1
            else:
                dedup_merged += 1

        experts_grown = 0
        engram_added = 0
        if (
            allow_growth
            and not any(layer.moe.expert_map is not None for layer in self.model.cortex.layers)
            and not rolled_back
            and scored_new
            and train_loss_after > self.growth_surprise_threshold
        ):
            # Grow 1 expert in the layer with highest load concentration (within cap)
            residual_mat = (
                torch.cat(residual_chunks, dim=0) if residual_chunks else None
            )
            target_layer = max(
                self.model.cortex.layers,
                key=lambda lyr: float(lyr.moe.expert_load_ema.max().item()),
            )
            if len(target_layer.moe.experts) < self.max_experts_per_layer:
                target_layer.moe.grow_expert_from_residual(residual_mat)
                experts_grown += 1

            # Expand first Engram bank if present
            for lyr in self.model.cortex.layers:
                if lyr.engram is not None:
                    lyr.engram.expand_capacity(self.engram_growth_slots)
                    engram_added += self.engram_growth_slots
                    break

            # Rebuild optimizer parameter groups to include newly grown parameters
            self.optimizer = self._build_optimizer()

        params_after = sum(p.numel() for p in self.model.parameters())
        return SleepReport(
            sleep_index=self.sleep_count,
            kept_episodes=kept_episodes,
            dropped_water=dropped_water,
            dropped_noise=dropped_noise,
            dedup_merged=dedup_merged,
            pre_eval_loss=pre_eval,
            post_eval_loss=post_eval,
            rolled_back=rolled_back,
            train_loss_before=train_loss_before,
            train_loss_after=train_loss_after,
            experts_grown=experts_grown,
            engram_slots_added=engram_added,
            total_params_before=params_before,
            total_params_after=params_after,
        )
