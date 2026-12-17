"""语料读取、分词缓存、批采样（投料与训练共用）。"""
from __future__ import annotations

import glob
import hashlib
import json
import os

import torch

from .tokenizer import CharTokenizer

TEXT_EXTS = {".txt", ".md", ".markdown", ".csv", ".tsv", ".jsonl", ".json",
             ".py", ".log", ".html", ".htm", ".yaml", ".yml", ".ini", ".rst"}
DOC_EXTS = {".docx", ".pdf"}


def _read_one(path: str) -> str | None:
    ext = os.path.splitext(path)[1].lower()
    if ext in TEXT_EXTS:
        for enc in ("utf-8", "utf-8-sig", "gbk", "gb18030", "latin-1"):
            try:
                with open(path, "r", encoding=enc) as f:
                    return f.read()
            except (UnicodeDecodeError, LookupError):
                continue
        return None
    if ext == ".docx":
        try:
            import docx  # python-docx，可选
        except ImportError:
            print(f"  [跳过] {path} 需要 python-docx：pip install python-docx")
            return None
        d = docx.Document(path)
        return "\n".join(p.text for p in d.paragraphs)
    if ext == ".pdf":
        try:
            from pypdf import PdfReader  # 可选
        except ImportError:
            print(f"  [跳过] {path} 需要 pypdf：pip install pypdf")
            return None
        reader = PdfReader(path)
        return "\n".join((pg.extract_text() or "") for pg in reader.pages)
    return None


def collect_paths(paths: list[str]) -> list[str]:
    out = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                for fn in files:
                    fp = os.path.join(root, fn)
                    if os.path.splitext(fn)[1].lower() in TEXT_EXTS | DOC_EXTS:
                        out.append(fp)
        elif os.path.isfile(p):
            out.append(p)
        else:
            hits = glob.glob(p)
            out.extend(h for h in hits if os.path.isfile(h))
    return sorted(set(out))


def read_docs(paths: list[str]) -> list[tuple[str, str]]:
    """返回 [(source, text)]，自动去重（按内容 hash）。"""
    docs, seen = [], set()
    for fp in collect_paths(paths):
        text = _read_one(fp)
        if not text or not text.strip():
            continue
        h = hashlib.md5(text.encode("utf-8", "ignore")).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        docs.append((fp, text))
    return docs


class Corpus:
    """token id 流 + 随机窗口采样。"""

    def __init__(self, ids: torch.Tensor, tokenizer: CharTokenizer):
        self.ids = ids.long()
        self.tokenizer = tokenizer

    def __len__(self):
        return self.ids.numel()

    @staticmethod
    def from_docs(docs: list[tuple[str, str]], tokenizer: CharTokenizer, add_eos: bool = True) -> "Corpus":
        chunks = []
        for _, text in docs:
            chunks.append(torch.tensor(tokenizer.encode(text, add_eos=add_eos), dtype=torch.long))
        if not chunks:
            return Corpus(torch.zeros(0, dtype=torch.long), tokenizer)
        return Corpus(torch.cat(chunks), tokenizer)

    def save(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save({"ids": self.ids, "chars": self.tokenizer.itos[len(
            __import__("jepla.tokenizer", fromlist=["SPECIALS"]).SPECIALS):]}, path)

    @staticmethod
    def load(path: str, tokenizer: CharTokenizer | None = None) -> "Corpus":
        blob = torch.load(path, weights_only=False)
        tok = tokenizer or CharTokenizer(blob["chars"])
        return Corpus(blob["ids"], tok)

    def batch(self, batch_size: int, seq_len: int, generator: torch.Generator | None = None):
        if len(self) <= seq_len + 1:
            pad = seq_len + 1 - len(self)
            ids = torch.cat([self.ids, torch.full((max(pad, 0),), self.tokenizer.eos_id)])
            wins = ids.unsqueeze(0).expand(batch_size, -1)
            return wins[:, :seq_len], wins[:, 1:seq_len + 1]
        starts = torch.randint(0, len(self) - seq_len - 1, (batch_size,), generator=generator)
        idx = starts.unsqueeze(1) + torch.arange(seq_len + 1).unsqueeze(0)
        wins = self.ids[idx]
        return wins[:, :seq_len], wins[:, 1:seq_len + 1]


def build_corpus(paths: list[str], vocab_size: int, out_tok: str, out_corpus: str,
                 extra_docs: list[tuple[str, str]] | None = None):
    docs = read_docs(paths)
    if extra_docs:
        docs.extend(extra_docs)
    if not docs:
        raise SystemExit("没有读到任何文本，请检查路径")
    tok = CharTokenizer.build([t for _, t in docs], vocab_size=vocab_size)
    corpus = Corpus.from_docs(docs, tok)
    tok.save(out_tok)
    corpus.save(out_corpus)
    print(f"语料：{len(docs)} 篇，{corpus.ids.numel():,} tokens，词表 {len(tok)}")
    return corpus, tok
