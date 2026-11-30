"""Interactive HuesV2 terminal with associative Brainstem tags, archive recall, and 3-phase sleep."""

from pathlib import Path
import time
import torch

from .config import HuesV2Config
from .data_huesos import collect_huesos_corpus
from .model import HuesV2Model
from .sleep import EpisodeArchive, SleepConsolidator, SleepReport
from .tokenizer import ByteBPETokenizer
from .trainer import resolve_device


class HuesV2ChatSession:
    """Manages interactive inference, working context buffer, associative recall, and sleep."""

    def __init__(
        self,
        model: HuesV2Model,
        tokenizer: ByteBPETokenizer,
        archive_path: str | Path = "hues_v2_archive.sqlite3",
        checkpoint_path: str | Path = "hues_v2.pt",
        tokenizer_path: str | Path = "hues_v2_tokenizer.json",
        context_token_limit: int = 512,
        temperature: float = 0.0,
        repetition_penalty: float = 1.08,
        frequency_penalty: float = 0.0,
        no_repeat_ngram_size: int = 3,
        max_new_tokens: int = 64,
        speculative: bool = True,
    ) -> None:
        self.model = model
        self.device = next(model.parameters()).device
        self.tokenizer = tokenizer
        self.checkpoint_path = Path(checkpoint_path)
        self.tokenizer_path = Path(tokenizer_path)
        self.context_token_limit = context_token_limit
        self.temperature = temperature
        self.repetition_penalty = repetition_penalty
        self.frequency_penalty = frequency_penalty
        self.no_repeat_ngram_size = no_repeat_ngram_size
        self.max_new_tokens = max_new_tokens
        self.speculative = speculative

        self.archive = EpisodeArchive(archive_path)
        self.tok_sig = tokenizer.signature()
        self.sleep = SleepConsolidator(
            model,
            archive=self.archive,
            base_lr=1e-3,
            freeze_stem=True,
            apollo_rank=min(16, max(4, model.cfg.d_cortex // 16)),
            tok_sig=self.tok_sig,
        )
        self.working_buffer: list[tuple[str, list[int]]] = []
        self.working_tokens = 0
        self.eval_anchors: list[list[int]] = []

    def close(self) -> None:
        self.archive.close()

    def save_all(self) -> None:
        self.model.save_checkpoint(
            self.checkpoint_path,
            extra_meta={"sleep_cycles": self.sleep.sleep_count},
        )
        self.tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save(self.tokenizer_path)

    def inspect_tags(self, text: str) -> dict:
        ids = self.tokenizer.encode(text, add_bos=True)
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        analysis = self.model.analyze_prompt(x)
        memories = self.archive.retrieve_similar(
            analysis["assoc_query"][0], top_k=3, tok_sig=self.tok_sig
        )
        return {
            "top_tags": analysis["top_tags"],
            "loops_used": analysis["loops_used"],
            "recalled": [(sim, mem[:120]) for sim, mem in memories if sim > 0.35],
        }

    def teach(self, question: str, answer: str) -> int:
        formatted = f"<user> {question.strip()} <assistant> {answer.strip()}"
        ids = self.tokenizer.encode(formatted, add_bos=True, add_eos=True)
        self.working_buffer.append((formatted, ids))
        self.working_tokens += len(ids)
        if len(self.eval_anchors) < 16:
            self.eval_anchors.append(ids)
        return len(ids)

    def feed_path(self, raw_path: str | Path, max_chunks: int = 200) -> int:
        p = Path(raw_path).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"Path not found: {raw_path}")

        added = 0
        if p.is_dir():
            # Use HuesOS-aware filter when directory looks like a repo, otherwise plain text walk
            chunks = collect_huesos_corpus(p)
            if not chunks:
                for fp in sorted(p.rglob("*")):
                    if fp.is_file() and fp.suffix in {".txt", ".md", ".rs", ".py"}:
                        txt = fp.read_text(encoding="utf-8", errors="ignore")
                        for i in range(0, len(txt), 1200):
                            part = txt[i : i + 1200].strip()
                            if len(part) >= 20:
                                ids = self.tokenizer.encode(part, add_bos=True, add_eos=True)
                                self.working_buffer.append((part, ids))
                                self.working_tokens += len(ids)
                                added += 1
                                if added >= max_chunks:
                                    return added
            else:
                for ch in chunks[:max_chunks]:
                    ids = self.tokenizer.encode(ch.text, add_bos=True, add_eos=True)
                    self.working_buffer.append((ch.text, ids))
                    self.working_tokens += len(ids)
                    added += 1
        else:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for i in range(0, len(txt), 1200):
                part = txt[i : i + 1200].strip()
                if len(part) >= 20:
                    ids = self.tokenizer.encode(part, add_bos=True, add_eos=True)
                    self.working_buffer.append((part, ids))
                    self.working_tokens += len(ids)
                    added += 1
                    if added >= max_chunks:
                        break
        return added

    def run_sleep(self, allow_growth: bool = True) -> SleepReport | None:
        if not self.working_buffer:
            return None
        rep = self.sleep.run_sleep_cycle(
            self.working_buffer,
            eval_sequences=self.eval_anchors or None,
            steps_per_cycle=12,
            batch_size=2,
            allow_growth=allow_growth,
        )
        self.working_buffer.clear()
        self.working_tokens = 0
        return rep

    def reply(self, user_text: str) -> dict:
        t0 = time.perf_counter()
        user_ids = self.tokenizer.encode(f"<user> {user_text}", add_bos=True)
        analysis = self.model.analyze_prompt(
            torch.tensor([user_ids], dtype=torch.long, device=self.device)
        )
        recalled = [
            (sim, txt)
            for sim, txt in self.archive.retrieve_similar(
                analysis["assoc_query"][0], top_k=2, tok_sig=self.tok_sig
            )
            if sim > 0.75
        ]

        ctx_str = ""
        if recalled:
            snippets = " | ".join(txt[:160] for _, txt in recalled)
            ctx_str = f"<system> Память: {snippets} "

        prompt_text = f"{ctx_str}<user> {user_text.strip()} <assistant>"
        prompt_ids = self.tokenizer.encode(prompt_text, add_bos=True)
        prompt_t = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)

        out_ids, new_titans, info = self.model.generate(
            prompt_t,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            repetition_penalty=self.repetition_penalty,
            frequency_penalty=self.frequency_penalty,
            no_repeat_ngram_size=self.no_repeat_ngram_size,
            eos_id=self.tokenizer.eos_id,
            speculative=self.speculative,
            titans_states=self.sleep.titans_states,
            update_titans=True,
            return_info=True,
        )
        if new_titans is not None:
            self.sleep.titans_states = new_titans

        gen_only = out_ids[0, len(prompt_ids) :].tolist()
        text_reply = self.tokenizer.decode(gen_only, skip_special=True).strip()
        elapsed = max(1e-6, time.perf_counter() - t0)
        tok_s = len(gen_only) / elapsed

        turn_text = f"<user> {user_text.strip()} <assistant> {text_reply}"
        turn_ids = self.tokenizer.encode(turn_text, add_bos=True, add_eos=True)
        self.working_buffer.append((turn_text, turn_ids))
        self.working_tokens += len(turn_ids)

        surprises = [st.last_surprise for st in self.sleep.titans_states.values()]
        mean_surprise = sum(surprises) / len(surprises) if surprises else 0.0

        return {
            "reply": text_reply,
            "top_tags": info["top_tags"],
            "loops_used": info["loops_used"],
            "spec_accepted": info["spec_accepted"],
            "spec_drafted": info["spec_drafted"],
            "tok_per_sec": tok_s,
            "titans_surprise": mean_surprise,
            "recalled_count": len(recalled),
        }

    def stats(self) -> dict:
        rep = self.model.parameter_report()
        return {
            "total_params": rep["total"],
            "active_params": rep["active_stem_plus_cortex"],
            "experts_per_layer": [len(l.moe.experts) for l in self.model.cortex.layers],
            "archive_episodes": self.archive.count(),
            "working_tokens": self.working_tokens,
            "context_token_limit": self.context_token_limit,
            "sleep_cycles": self.sleep.sleep_count,
        }


def run_interactive_chat(
    preset: str = "small",
    ckpt_path: str | None = None,
    tok_path: str | None = None,
    archive_path: str = "hues_v2_archive.sqlite3",
    temperature: float = 0.0,
    repetition_penalty: float = 1.08,
    frequency_penalty: float = 0.0,
    no_repeat_ngram_size: int = 3,
    max_new_tokens: int = 128,
    device: str = "auto",
) -> None:
    dev = resolve_device(device)
    ckpt = Path(ckpt_path) if ckpt_path else Path("hues_v2.pt")
    tok_p = Path(tok_path) if tok_path else Path("hues_v2_tokenizer.json")

    if tok_p.exists():
        tokenizer = ByteBPETokenizer.load(tok_p)
    else:
        tokenizer = ByteBPETokenizer()

    if ckpt.exists():
        model, meta = HuesV2Model.load_checkpoint(ckpt, map_location=dev)
        print(f"Loaded checkpoint {ckpt} on {dev} (meta={meta})")
    else:
        if preset == "500m":
            cfg = HuesV2Config.prototype_500m()
        elif preset == "tiny":
            cfg = HuesV2Config.tiny_debug()
        else:
            cfg = HuesV2Config.small_30m()
        model = HuesV2Model(cfg).to(dev)
        print(f"Initialized fresh HuesV2 ({preset} on {dev}: {model.parameter_report()['total']:,} params)")

    session = HuesV2ChatSession(
        model=model,
        tokenizer=tokenizer,
        archive_path=archive_path,
        checkpoint_path=ckpt,
        tokenizer_path=tok_p,
        temperature=temperature,
        repetition_penalty=repetition_penalty,
        frequency_penalty=frequency_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
        max_new_tokens=max_new_tokens,
    )

    print("=" * 72)
    print("HuesV2 Chat | Commands: /tags <txt>, /teach q | a, /feed <path>, /sleep, /stats, /exit")
    print("=" * 72)
    try:
        while True:
            try:
                user_in = input("\nТы > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nSaving & exiting...")
                session.save_all()
                break

            if not user_in:
                continue
            if user_in == "/exit":
                session.save_all()
                break
            if user_in == "/stats":
                st = session.stats()
                print(
                    f"Params: {st['total_params']:,} (active {st['active_params']:,}) | "
                    f"Archive: {st['archive_episodes']} | Buffer: {st['working_tokens']}/{st['context_token_limit']} | "
                    f"Sleeps: {st['sleep_cycles']}"
                )
                continue
            if user_in == "/sleep":
                rep = session.run_sleep()
                if rep is None:
                    print("Working buffer is empty.")
                else:
                    print(
                        f"Sleep #{rep.sleep_index}: kept={rep.kept_episodes}, dedup={rep.dedup_merged}, "
                        f"rolled_back={rep.rolled_back}, params={rep.total_params_before:,}->{rep.total_params_after:,}"
                    )
                continue
            if user_in.startswith("/tags "):
                info = session.inspect_tags(user_in[6:].strip())
                tags_s = ", ".join(f"{t}:{p:.2f}" for t, p in info["top_tags"])
                print(f"[Stem loops={info['loops_used']}] Tags: [{tags_s}]")
                continue
            if user_in.startswith("/teach "):
                payload = user_in[7:].strip()
                if "|" in payload:
                    q, a = [s.strip() for s in payload.split("|", 1)]
                    n_tok = session.teach(q, a)
                    print(f"Recorded lesson ({n_tok} tok). Buffer={session.working_tokens}/{session.context_token_limit}")
                    if session.working_tokens >= session.context_token_limit:
                        session.run_sleep()
                else:
                    print("Format: /teach question | answer")
                continue
            if user_in.startswith("/feed "):
                path_arg = user_in[6:].strip()
                try:
                    n_chunks = session.feed_path(path_arg)
                    print(f"Queued {n_chunks} chunks ({session.working_tokens} tok). Running sleep...")
                    rep = session.run_sleep()
                    if rep:
                        print(
                            f"Sleep #{rep.sleep_index}: kept={rep.kept_episodes}, "
                            f"params={rep.total_params_before:,}->{rep.total_params_after:,}"
                        )
                except Exception as e:
                    print(f"Feed error: {e}")
                continue

            res = session.reply(user_in)
            tags_s = " ".join(f"{t}:{p:.2f}" for t, p in res["top_tags"][:4])
            print(
                f"[Stem loops={res['loops_used']} | {tags_s} | "
                f"spec={res['spec_accepted']}/{res['spec_drafted']} | "
                f"{res['tok_per_sec']:.1f} tok/s | surprise={res['titans_surprise']:.3f}]"
            )
            print(f"HuesV2 > {res['reply']}")

            if session.working_tokens >= session.context_token_limit:
                rep = session.run_sleep()
                if rep:
                    print(f"[Auto-sleep #{rep.sleep_index}] params={rep.total_params_after:,}")
    finally:
        session.close()
