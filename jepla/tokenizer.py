"""字符级分词器（中文友好，零依赖）。

为什么用字符级：
  * 中文单字本身信息密度高，字符级在十几 M 参数规模下比 BPE 更稳、更省参数（表小）；
  * 无需额外依赖（不装 tokenizers/sentencepiece）；
  * 词表可在投料时增量扩充（见 `extend`）。
"""
from __future__ import annotations

import json
import os
from collections import Counter

PAD, UNK, BOS, EOS, MASK = "<pad>", "<unk>", "<bos>", "<eos>", "<mask>"
SPECIALS = [PAD, UNK, BOS, EOS, MASK]


class CharTokenizer:
    def __init__(self, chars: list[str]):
        self.itos = list(SPECIALS) + list(chars)
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        self.pad_id = self.stoi[PAD]
        self.unk_id = self.stoi[UNK]
        self.bos_id = self.stoi[BOS]
        self.eos_id = self.stoi[EOS]
        self.mask_id = self.stoi[MASK]

    # ---------- 构建 ----------
    @classmethod
    def build(cls, texts, vocab_size: int = 8192, min_count: int = 1) -> "CharTokenizer":
        counter = Counter()
        for t in texts:
            counter.update(t)
        cap = max(64, vocab_size - len(SPECIALS))
        chars = [c for c, n in counter.most_common() if n >= min_count][:cap]
        return cls(chars)

    def extend(self, texts, vocab_size: int = 8192) -> int:
        """投料时把新字符加入词表，返回新增数量。"""
        cap = max(64, vocab_size - len(SPECIALS))
        known = set(self.stoi)
        counter = Counter()
        for t in texts:
            for ch in t:
                if ch not in known:
                    counter[ch] += 1
        added = 0
        for ch, _ in counter.most_common():
            if len(self.itos) - len(SPECIALS) >= cap:
                break
            self.stoi[ch] = len(self.itos)
            self.itos.append(ch)
            added += 1
        return added

    # ---------- 编解码 ----------
    def encode(self, text: str, add_eos: bool = False, max_len: int | None = None) -> list[int]:
        ids = [self.stoi.get(ch, self.unk_id) for ch in text]
        if max_len is not None:
            ids = ids[:max_len]
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids) -> str:
        out = []
        n = len(self.itos)
        for i in ids:
            if isinstance(i, int) or hasattr(i, "item"):
                i = int(i)
                if i < len(SPECIALS) or i >= n:   # 跳过特殊符与越界 id
                    continue
                out.append(self.itos[i])
        return "".join(out)

    def __len__(self):
        return len(self.itos)

    # ---------- 存取 ----------
    def save(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"chars": self.itos[len(SPECIALS):]}, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "CharTokenizer":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return cls(raw["chars"])
