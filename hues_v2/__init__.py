"""HuesV2 public API.

The tokenizer, corpus utilities, and tag inference are useful without PyTorch, so
model-facing exports are imported lazily. This also keeps ``import hues_v2``
lightweight for tooling that only needs those pure-Python utilities.
"""

from importlib import import_module


_EXPORTS: dict[str, str] = {
    "ApolloOptimizer": ".apollo",
    "clip_grad_norm_safe": ".apollo",
    "BaselineConfig": ".baseline",
    "BaselineGPT": ".baseline",
    "load_any_checkpoint": ".baseline",
    "evaluate_model_benchmarks": ".benchmark",
    "format_benchmark_comparison": ".benchmark",
    "get_benchmark_forbidden_texts": ".benchmark",
    "run_ru_grammar_benchmark": ".benchmark",
    "run_rust_coding_benchmark": ".benchmark",
    "HuesV2ChatSession": ".chat",
    "run_interactive_chat": ".chat",
    "HuesV2Config": ".config",
    "CortexOutput": ".cortex",
    "DeepSeekMoELayer": ".cortex",
    "HuesV2Cortex": ".cortex",
    "HuesV2CortexLayer": ".cortex",
    "CorpusChunk": ".data_huesos",
    "build_huesos_qa_chunks": ".data_huesos",
    "collect_huesos_corpus": ".data_huesos",
    "BUILTIN_RU_DOCS": ".datasets",
    "BUILTIN_RUST_DOCS": ".datasets",
    "build_balanced_dataset": ".datasets",
    "dedup_repeated_lines": ".datasets",
    "fetch_hf_corpus": ".datasets",
    "fetch_rust_github_repo": ".datasets",
    "fetch_wikipedia_ru": ".datasets",
    "EngramMemory": ".engram",
    "HuesV2Model": ".model",
    "ROUTING_MODES": ".moe",
    "ROUTING_THRESHOLD": ".moe",
    "ROUTING_TOPK": ".moe",
    "EpisodeArchive": ".sleep",
    "SleepConsolidator": ".sleep",
    "SleepReport": ".sleep",
    "HuesV2Brainstem": ".stem",
    "StemOutput": ".stem",
    "CORE_TAGS": ".tags",
    "format_top_tags": ".tags",
    "infer_tags_from_text": ".tags",
    "tags_to_multihot": ".tags",
    "TitansLTM": ".titans",
    "TitansState": ".titans",
    "ByteBPETokenizer": ".tokenizer",
    "HuesV2Trainer": ".trainer",
    "TrainConfig": ".trainer",
    "load_training_samples": ".trainer",
    "pack_training_samples": ".trainer",
    "resolve_device": ".trainer",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    """Load public objects on first access, keeping utility imports torch-free."""
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
