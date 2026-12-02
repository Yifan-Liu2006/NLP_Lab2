import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def read_json(path):
    with Path(path).open(encoding="utf-8") as source:
        return json.load(source)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


class NewsDataset(Dataset):
    def __init__(self, data_dir, word_dir, split, max_tokens):
        vocabulary = read_json(word_dir / "neural_word_vocab.json")["word_to_id"]
        token_path = word_dir / f"{split}.tokens.jsonl"
        row_path = data_dir / f"{split}.jsonl"
        sample_count = sum(1 for _ in read_jsonl(row_path))
        self.input_ids = np.zeros((sample_count, max_tokens), dtype=np.int64)
        self.lengths = np.zeros(sample_count, dtype=np.int64)
        self.labels = np.zeros(sample_count, dtype=np.int64)
        self.sample_ids = []
        unknown_count = 0
        total_tokens = 0
        truncated_count = 0
        for index, pair in enumerate(itertools.zip_longest(read_jsonl(row_path), read_jsonl(token_path))):
            row, token_row = pair
            if row is None or token_row is None or row["sample_id"] != token_row["sample_id"]:
                raise ValueError(f"Unaligned public data and tokens: {split}, row {index}")
            tokens = token_row["tokens"]
            if not tokens:
                raise ValueError(f"Empty token sequence: {row['sample_id']}")
            encoded = [vocabulary.get(token, 1) for token in tokens[:max_tokens]]
            self.input_ids[index, :len(encoded)] = encoded
            self.lengths[index] = len(encoded)
            self.labels[index] = row["label_id"]
            self.sample_ids.append(row["sample_id"])
            unknown_count += sum(token not in vocabulary for token in tokens)
            total_tokens += len(tokens)
            truncated_count += len(tokens) > max_tokens
        self.statistics = {
            "split": split,
            "samples": sample_count,
            "max_tokens": max_tokens,
            "oov_token_ratio_before_truncation": unknown_count / total_tokens,
            "truncated_samples": truncated_count,
            "truncated_sample_ratio": truncated_count / sample_count,
        }

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.input_ids[index], self.lengths[index], self.labels[index], index


def collate_news(batch):
    input_ids, lengths, labels, indices = zip(*batch)
    lengths = torch.tensor(lengths, dtype=torch.long)
    width = int(lengths.max())
    return (
        torch.from_numpy(np.stack(input_ids)[:, :width].copy()),
        lengths,
        torch.tensor(labels, dtype=torch.long),
        torch.tensor(indices, dtype=torch.long),
    )
