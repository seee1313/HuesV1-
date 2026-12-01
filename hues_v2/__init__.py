"""HuesV2: Associative Brainstem + Sparse MoE/Engram/Titans Cortex + MTP Speculative Decoding."""

from .apollo import ApolloOptimizer, clip_grad_norm_safe
from .baseline import BaselineConfig, BaselineGPT, load_any_checkpoint
from .benchmark import (
    evaluate_model_benchmarks,
    format_benchmark_comparison,
    get_benchmark_forbidden_texts,
    run_ru_grammar_benchmark,
    run_rust_coding_benchmark,
)
from .chat import HuesV2ChatSession, run_interactive_chat
from .config import HuesV2Config
from .cortex import CortexOutput, DeepSeekMoELayer, HuesV2Cortex, HuesV2CortexLayer
from .data_huesos import CorpusChunk, build_huesos_qa_chunks, collect_huesos_corpus
from .datasets import (
    BUILTIN_RU_DOCS,
    BUILTIN_RUST_DOCS,
    build_balanced_dataset,
    dedup_repeated_lines,
    fetch_hf_corpus,
    fetch_rust_github_repo,
    fetch_wikipedia_ru,
)
from .engram import EngramMemory
from .model import HuesV2Model
from .moe import ROUTING_MODES, ROUTING_THRESHOLD, ROUTING_TOPK
from .sleep import EpisodeArchive, SleepConsolidator, SleepReport
from .stem import HuesV2Brainstem, StemOutput
from .tags import CORE_TAGS, format_top_tags, infer_tags_from_text, tags_to_multihot
from .titans import TitansLTM, TitansState
from .tokenizer import ByteBPETokenizer
from .trainer import (
    HuesV2Trainer,
    TrainConfig,
    load_training_samples,
    pack_training_samples,
    resolve_device,
)

__all__ = [
    "ApolloOptimizer",
    "BUILTIN_RU_DOCS",
    "BUILTIN_RUST_DOCS",
    "BaselineConfig",
    "BaselineGPT",
    "ByteBPETokenizer",
    "CORE_TAGS",
    "CorpusChunk",
    "CortexOutput",
    "DeepSeekMoELayer",
    "EngramMemory",
    "EpisodeArchive",
    "HuesV2Brainstem",
    "HuesV2ChatSession",
    "HuesV2Config",
    "HuesV2Cortex",
    "HuesV2CortexLayer",
    "HuesV2Model",
    "HuesV2Trainer",
    "ROUTING_MODES",
    "ROUTING_THRESHOLD",
    "ROUTING_TOPK",
    "SleepConsolidator",
    "SleepReport",
    "StemOutput",
    "TitansLTM",
    "TitansState",
    "TrainConfig",
    "build_balanced_dataset",
    "build_huesos_qa_chunks",
    "clip_grad_norm_safe",
    "collect_huesos_corpus",
    "dedup_repeated_lines",
    "evaluate_model_benchmarks",
    "fetch_hf_corpus",
    "fetch_rust_github_repo",
    "fetch_wikipedia_ru",
    "format_benchmark_comparison",
    "format_top_tags",
    "get_benchmark_forbidden_texts",
    "infer_tags_from_text",
    "load_any_checkpoint",
    "load_training_samples",
    "pack_training_samples",
    "resolve_device",
    "run_interactive_chat",
    "run_ru_grammar_benchmark",
    "run_rust_coding_benchmark",
    "tags_to_multihot",
]
