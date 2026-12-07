"""Build isolated, train-only vocabularies and aligned caches for the P2 study."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import itertools
import json
import logging
import os
from pathlib import Path
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from common import ROOT, canonical_sha256, file_sha256, length_statistics, read_json, read_rows, write_json

PLAN = ROOT / "configs/analysis/p2_granularity.json"
BASE = ROOT / "data/p2_granularity"
RESULTS = ROOT / "results/p2_granularity"
IMPLEMENTATIONS = [
    "scripts/prepare_p2_granularity.py", "scripts/run_p2_granularity.py",
    "scripts/analyze_p2_granularity.py", "scripts/verify_p2_granularity.py",
    "scripts/train_neural.py", "scripts/test_neural.py", "scripts/common.py",
    "scripts/evaluate.py", "src/neural/data.py", "src/neural/models.py",
    "scripts/analyze_paired_f1.py",
]


def padded_vocabulary(tokens, size):
    unique = list(dict.fromkeys(t for t in tokens if t not in ("[PAD]", "[UNK]")))
    if len(unique) + 2 > size:
        raise ValueError("Active vocabulary exceeds the allocated embedding table")
    vocabulary = {"[PAD]": 0, "[UNK]": 1}
    vocabulary.update({token: index + 2 for index, token in enumerate(unique)})
    active = len(vocabulary)
    index = 0
    while len(vocabulary) < size:
        token = f"[P2_UNUSED_{index:05d}]"
        index += 1
        if token not in vocabulary:
            vocabulary[token] = len(vocabulary)
    return vocabulary, active


def input_text(text, condition, prefix_characters):
    if condition == "prefix512":
        return text[:prefix_characters]
    if condition == "token512":
        return text
    raise ValueError(f"Unknown condition: {condition}")


def token_ends(text, tokens):
    cursor = 0
    ends = []
    for token in tokens:
        start = text.find(token, cursor)
        if start < 0:
            raise ValueError("Token sequence does not align to original characters")
        cursor = start + len(token)
        ends.append(cursor)
    return ends


def describe(records, vocabulary, max_tokens):
    lengths = []
    unknown_before = unknown_after = count_before = count_after = truncated = 0
    character_ranges = []
    coverage = []
    for row in records:
        tokens = row["tokens"]
        selected = tokens[:max_tokens]
        lengths.append(len(tokens))
        unknown_before += sum(t not in vocabulary for t in tokens)
        unknown_after += sum(t not in vocabulary for t in selected)
        count_before += len(tokens)
        count_after += len(selected)
        truncated += len(tokens) > max_tokens
        end = row["token_ends"][len(selected) - 1]
        character_ranges.append(end)
        coverage.append(end / row["original_characters"])
    return {
        "samples": len(lengths), "token_lengths_before_truncation": length_statistics(lengths),
        "tokens_before_truncation": count_before, "tokens_after_truncation": count_after,
        "unk_tokens_before_truncation": unknown_before, "unk_tokens_after_truncation": unknown_after,
        "unk_ratio_before_truncation": unknown_before / count_before,
        "unk_ratio_after_truncation": unknown_after / count_after,
        "truncated_samples": truncated, "truncated_sample_ratio": truncated / len(lengths),
        "retained_character_endpoint": length_statistics(character_ranges),
        "mean_retained_original_character_ratio": sum(coverage) / len(coverage),
        "character_coverage_definition": "last retained token end / normalized original code-point length; trailing whitespace excluded",
    }


def prepare():
    import jieba
    import tokenizers
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    started = time.perf_counter()
    if BASE.exists() or RESULTS.exists():
        raise FileExistsError("P2 v1 outputs already exist; use a new version instead of overwriting")
    plan = read_json(PLAN)
    if jieba.__version__ != "0.42.1" or tokenizers.__version__ != "0.22.2":
        raise ValueError("Use pinned jieba==0.42.1 and tokenizers==0.22.2")
    data = ROOT / "data/processed"
    public = read_json(data / "manifest.json")
    identity = {key: public[key] for key in ("protocol", "source_sha256", "implementation_sha256", "artifacts_sha256")}
    if canonical_sha256(identity) != public["data_version"]:
        raise ValueError("Invalid public data manifest")
    for name in ("train.jsonl", "val.jsonl", "test.jsonl", "label_mapping.json"):
        if file_sha256(data / name) != public["artifacts_sha256"][name]:
            raise ValueError(f"Public data changed: {name}")
    BASE.mkdir(parents=True)
    RESULTS.mkdir(parents=True)
    freeze = {
        "status": "registered_before_new_training_and_results",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "plan": plan, "plan_sha256": file_sha256(PLAN),
        "data_version": public["data_version"],
        "implementation_sha256": {name: file_sha256(ROOT / name) for name in IMPLEMENTATIONS},
        "model_template_sha256": file_sha256(ROOT / plan["model_template"]),
        "packages": {"jieba": jieba.__version__, "tokenizers": tokenizers.__version__},
    }
    write_json(RESULTS / "design_freeze.json", freeze)
    jieba.setLogLevel(logging.WARNING)
    segmenter = jieba.Tokenizer()
    segmenter.initialize()
    bpe = Tokenizer(models.BPE(unk_token="[UNK]"))
    bpe.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    trainer = trainers.BpeTrainer(
        vocab_size=plan["bpe_vocabulary_size"], min_frequency=plan["bpe_min_frequency"],
        special_tokens=["[PAD]", "[UNK]"], show_progress=False,
    )
    bpe.train_from_iterator((r["text"] for r in read_rows(data / "train.jsonl")),
                            trainer=trainer, length=49638)
    bpe.save(str(BASE / "bpe_tokenizer.json"))
    print("BPE fitted on training texts only", flush=True)
    counts = Counter()
    for row in read_rows(data / "train.jsonl"):
        counts.update(c for c in row["text"] if not c.isspace())
    chars = [c for c, n in sorted(counts.items(), key=lambda x: (-x[1], x[0]))
             if n >= plan["character_min_frequency"]][:plan["allocated_vocabulary_size"] - 2]
    old_words = read_json(ROOT / "data/word_cache/neural_word_vocab.json")["word_to_id"]
    old_manifest = read_json(ROOT / "data/word_cache/manifest.json")
    if old_manifest["source_data_version"] != public["data_version"]:
        raise ValueError("Word vocabulary belongs to a different public dataset")
    if file_sha256(ROOT / "data/word_cache/neural_word_vocab.json") != old_manifest["artifacts_sha256"]["neural_word_vocab.json"]:
        raise ValueError("Historical training word vocabulary changed")
    bpe_vocab = bpe.get_vocab()
    tokens_by_kind = {
        "word": sorted(old_words, key=old_words.get),
        "char": chars,
        "bpe": sorted(bpe_vocab, key=bpe_vocab.get),
    }
    vocabularies = {}
    for kind, tokens in tokens_by_kind.items():
        vocabulary, active = padded_vocabulary(tokens, plan["allocated_vocabulary_size"])
        if kind == "word" and vocabulary != old_words:
            raise ValueError("Historical word vocabulary ordering changed")
        vocabularies[kind] = (vocabulary, active)
    caches = []
    for condition, kind in itertools.product(plan["conditions"], plan["granularities"]):
        directory = BASE / f"{condition}_{kind}"
        directory.mkdir()
        vocabulary, active = vocabularies[kind]
        write_json(directory / "neural_word_vocab.json", {
            "word_to_id": vocabulary, "fit_split": "train",
            "active_vocabulary_size_including_specials": active,
            "allocated_vocabulary_size": len(vocabulary),
            "unused_rows_policy": "reserved embedding rows never emitted by tokenizer",
        })
        statistics = {}
        for split in ("train", "val", "test"):
            token_path = directory / f"{split}.tokens.jsonl"
            with token_path.open("w", encoding="utf-8", newline="\n") as target:
                for row in read_rows(data / f"{split}.jsonl"):
                    text = input_text(row["text"], condition, plan["prefix_characters"])
                    if kind == "word":
                        tokens = [t for t in segmenter.cut(text, HMM=True) if t.strip()]
                        ends = token_ends(text, tokens)
                    elif kind == "char":
                        pairs = [(c, i + 1) for i, c in enumerate(text) if not c.isspace()]
                        tokens, ends = map(list, zip(*pairs))
                    else:
                        encoded = bpe.encode(text, add_special_tokens=False)
                        tokens = encoded.tokens
                        # Keep unseen characters distinguishable from the literal reserved UNK key.
                        tokens = ["\x00P2_UNSEEN" if index == 1 else token
                                  for index, token in zip(encoded.ids, tokens)]
                        ends = [end for start, end in encoded.offsets]
                    if not tokens:
                        raise ValueError(f"Empty P2 input: {row['sample_id']}")
                    if condition == "prefix512" and len(tokens) > plan["max_tokens"]:
                        raise ValueError("Fixed-prefix condition suffered additional token truncation")
                    target.write(json.dumps({
                        "sample_id": row["sample_id"], "tokens": tokens, "token_ends": ends,
                        "original_characters": len(row["text"]), "input_characters": len(text),
                    }, ensure_ascii=False, separators=(",", ":")) + "\n")
            statistics[split] = describe(read_rows(token_path), vocabulary, plan["max_tokens"])
            print(f"Prepared {condition}/{kind}/{split}", flush=True)
        write_json(directory / "input_report.json", statistics)
        identity = {
            "source_data_version": public["data_version"],
            "plan_sha256": freeze["plan_sha256"], "granularity": kind, "condition": condition,
            "fit_split": "train", "allocated_vocabulary_size": len(vocabulary),
            "active_vocabulary_size": active,
            "tokenizer_sha256": file_sha256(BASE / "bpe_tokenizer.json") if kind == "bpe" else None,
            "historical_word_cache_version": old_manifest["word_cache_version"] if kind == "word" else None,
            "jieba_dictionary_sha256": file_sha256(Path(jieba.__file__).parent / "dict.txt") if kind == "word" else None,
            "artifacts_sha256": {name: file_sha256(directory / name) for name in [
                "neural_word_vocab.json", "train.tokens.jsonl", "val.tokens.jsonl",
                "test.tokens.jsonl", "input_report.json",
            ]},
        }
        manifest = {**identity, "word_cache_version": canonical_sha256(identity)}
        write_json(directory / "manifest.json", manifest)
        config = read_json(ROOT / plan["model_template"])
        config.update(
            owner="A+B", experiment_id=plan["experiment_id"],
            model_id=f"p2_{condition}_{kind}_textcnn_d300",
            description="Exploratory granularity study; equal allocated embedding size",
            input_representation=f"{condition}/{kind}",
            word_cache_version=manifest["word_cache_version"], seed_policy=[plan["seed"]],
            max_tokens=plan["max_tokens"],
        )
        config_path = ROOT / "configs/p2" / f"{condition}_{kind}.json"
        config_path.parent.mkdir(exist_ok=True)
        if config_path.exists():
            raise FileExistsError(config_path)
        write_json(config_path, config)
        caches.append({
            "condition": condition, "granularity": kind, "path": directory.relative_to(ROOT).as_posix(),
            "config": config_path.relative_to(ROOT).as_posix(),
            "config_sha256": file_sha256(config_path),
            "manifest_sha256": file_sha256(directory / "manifest.json"),
            "word_cache_version": manifest["word_cache_version"],
            "allocated_vocabulary_size": len(vocabulary), "active_vocabulary_size": active,
            "statistics": statistics,
        })
    write_json(RESULTS / "cache_index.json", {
        "data_version": public["data_version"], "caches": caches,
        "bpe_tokenizer_sha256": file_sha256(BASE / "bpe_tokenizer.json"),
        "preparation_seconds": time.perf_counter() - started,
    })
    print("All six independent P2 caches and configurations are ready", flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    prepare()
