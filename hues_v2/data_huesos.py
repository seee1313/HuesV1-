"""Dataset filtering and structural chunking for HuesOS-style Rust + Markdown repositories."""

from dataclasses import dataclass
from pathlib import Path
import re


EXCLUDED_DIRS = {
    ".git",
    "third_party",
    "ci-artifacts",
    "target",
    ".cargo",
    "node_modules",
    "__pycache__",
}

ALLOWED_ROOT_PREFIXES = ("crates/", "docs/", "tools/", "fuzz/")
ALLOWED_ROOT_FILES = {"README.md", "CONTRIBUTING.md"}
HEX_OR_NUM_RE = re.compile(r"\b0x[0-9a-fA-F_]+\b|\b[0-9]+\b")
RUST_SPLIT_RE = re.compile(
    r"^(?=(?:pub(?:\([^)]+\))?\s+)?(?:unsafe\s+)?(?:async\s+)?(?:fn|struct|enum|trait|impl|mod)\b)",
    re.MULTILINE,
)


@dataclass
class CorpusChunk:
    rel_path: str
    kind: str  # "rust" or "markdown"
    text: str


def is_hex_table_noisy(content: str, max_numeric_ratio: float = 0.35) -> bool:
    """Detect constant lookup tables (e.g. hardware register tables) that pollute text training."""
    tokens = re.findall(r"\S+", content)
    if len(tokens) < 40:
        return False
    num_hits = sum(1 for tok in tokens if HEX_OR_NUM_RE.fullmatch(tok.rstrip(",;")))
    return (num_hits / len(tokens)) > max_numeric_ratio


def should_include_file(rel_path: str, content: str) -> bool:
    norm = rel_path.replace("\\", "/")
    parts = norm.split("/")
    if any(part in EXCLUDED_DIRS for part in parts):
        return False
    if norm.endswith(".lock"):
        return False
    is_allowed_loc = norm in ALLOWED_ROOT_FILES or norm.startswith(ALLOWED_ROOT_PREFIXES)
    if not is_allowed_loc:
        return False
    if not (norm.endswith(".rs") or norm.endswith(".md")):
        return False
    if not content.strip():
        return False
    if norm.endswith(".rs") and is_hex_table_noisy(content):
        return False
    return True


def chunk_markdown(rel_path: str, content: str, max_chars: int = 1600) -> list[CorpusChunk]:
    lines = content.splitlines()
    sections: list[str] = []
    cur: list[str] = []

    for line in lines:
        if (line.startswith("# ") or line.startswith("## ")) and cur:
            sections.append("\n".join(cur).strip())
            cur = [line]
        else:
            cur.append(line)
    if cur:
        sections.append("\n".join(cur).strip())

    chunks: list[CorpusChunk] = []
    header = f"# file: {rel_path}\n"
    buf = ""
    for sec in sections:
        if not sec:
            continue
        if len(sec) > max_chars:
            if buf:
                chunks.append(CorpusChunk(rel_path=rel_path, kind="markdown", text=header + buf.strip()))
                buf = ""
            for start in range(0, len(sec), max_chars):
                part = sec[start : start + max_chars].strip()
                if part:
                    chunks.append(CorpusChunk(rel_path=rel_path, kind="markdown", text=header + part))
        elif len(buf) + len(sec) + 2 <= max_chars:
            buf = (buf + "\n\n" + sec) if buf else sec
        else:
            chunks.append(CorpusChunk(rel_path=rel_path, kind="markdown", text=header + buf.strip()))
            buf = sec
    if buf:
        chunks.append(CorpusChunk(rel_path=rel_path, kind="markdown", text=header + buf.strip()))
    return chunks


def chunk_rust(rel_path: str, content: str, max_chars: int = 1800) -> list[CorpusChunk]:
    raw_blocks = [b.strip() for b in RUST_SPLIT_RE.split(content) if b.strip()]
    chunks: list[CorpusChunk] = []
    header = f"// file: {rel_path}\n"
    buf = ""

    for blk in raw_blocks:
        if len(blk) > max_chars:
            if buf:
                chunks.append(CorpusChunk(rel_path=rel_path, kind="rust", text=header + buf.strip()))
                buf = ""
            lines = blk.splitlines()
            sub: list[str] = []
            sub_len = 0
            for ln in lines:
                if sub_len + len(ln) + 1 > max_chars and sub:
                    chunks.append(CorpusChunk(rel_path=rel_path, kind="rust", text=header + "\n".join(sub)))
                    sub = [ln]
                    sub_len = len(ln) + 1
                else:
                    sub.append(ln)
                    sub_len += len(ln) + 1
            if sub:
                chunks.append(CorpusChunk(rel_path=rel_path, kind="rust", text=header + "\n".join(sub)))
        elif len(buf) + len(blk) + 2 <= max_chars:
            buf = (buf + "\n\n" + blk) if buf else blk
        else:
            chunks.append(CorpusChunk(rel_path=rel_path, kind="rust", text=header + buf.strip()))
            buf = blk
    if buf:
        chunks.append(CorpusChunk(rel_path=rel_path, kind="rust", text=header + buf.strip()))
    return chunks


def collect_huesos_corpus(
    repo_root: str | Path, max_chars: int = 1600
) -> list[CorpusChunk]:
    root = Path(repo_root)
    if not root.exists():
        raise FileNotFoundError(f"Repository path not found: {repo_root}")

    chunks: list[CorpusChunk] = []
    for file_path in sorted(root.rglob("*")):
        if not file_path.is_file():
            continue
        rel = file_path.relative_to(root).as_posix()
        # Skip excluded directories early before reading
        if any(part in EXCLUDED_DIRS for part in rel.split("/")):
            continue
        if not (rel.endswith(".rs") or rel.endswith(".md")):
            continue
        try:
            content = file_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if not should_include_file(rel, content):
            continue
        if rel.endswith(".md"):
            chunks.extend(chunk_markdown(rel, content, max_chars=max_chars))
        else:
            chunks.extend(chunk_rust(rel, content, max_chars=max_chars))
    return chunks
