import argparse
import json
import logging
from collections import Counter
from pathlib import Path

from common import ROOT, canonical_sha256, file_sha256, length_statistics, read_json, read_rows, write_json


def build(data_dir, output_dir):
    import jieba

    manifest = read_json(data_dir / "manifest.json")
    settings = manifest["protocol"]["word_tokenization"]
    if jieba.__version__ != settings["version"]:
        raise ValueError(f"需要 jieba {settings['version']}，当前为 {jieba.__version__}")
    if (settings["mode"], settings["user_dictionary"], settings["stopwords"], settings["keep_punctuation"],
        settings["padding_id"], settings["unknown_id"]) != ("accurate", None, False, True, 0, 1):
        raise ValueError("修改分词或特殊词设置时必须同步更新脚本")
    output_dir.mkdir(parents=True, exist_ok=True)
    jieba.setLogLevel(logging.WARNING)
    tokenizer = jieba.Tokenizer()
    tokenizer.tmp_dir = str(output_dir.resolve())
    tokenizer.cache_file = "jieba-0.42.1.cache"
    counts = Counter()
    lengths = {}
    for split in ("train", "val", "test"):
        source = data_dir / f"{split}.jsonl"
        if file_sha256(source) != manifest["artifacts_sha256"][source.name]:
            raise ValueError(f"公共数据发生变化: {source.name}")
        split_lengths = []
        with (output_dir / f"{split}.tokens.jsonl").open("w", encoding="utf-8", newline="\n") as target:
            for row in read_rows(source):
                tokens = [token for token in tokenizer.cut(row["text"], HMM=settings["hmm"]) if token.strip()]
                if not tokens:
                    raise ValueError(f"样本分词后为空: {row['sample_id']}")
                if split == "train":
                    counts.update(tokens)
                split_lengths.append(len(tokens))
                target.write(json.dumps({"sample_id": row["sample_id"], "tokens": tokens},
                                        ensure_ascii=False, separators=(",", ":")) + "\n")
        lengths[split] = split_lengths
        print(f"完成 {split} 分词：{len(split_lengths)} 条", flush=True)
    words = [word for word, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
             if count >= settings["neural_min_count"] and word not in ("[PAD]", "[UNK]")]
    words = words[:settings["neural_max_words"]]
    word_to_id = {"[PAD]": 0, "[UNK]": 1, **{word: index + 2 for index, word in enumerate(words)}}
    write_json(output_dir / "neural_word_vocab.json", {"word_to_id": word_to_id,
               "train_frequency": {word: counts[word] for word in words}, "fit_split": "train"})
    report = {"vocabulary_size_including_specials": len(word_to_id), "training_distinct_tokens": len(counts),
              "default_max_tokens": settings["neural_default_max_tokens"], "splits": {}}
    for split, split_lengths in lengths.items():
        unknown = 0
        total = 0
        for row in read_rows(output_dir / f"{split}.tokens.jsonl"):
            unknown += sum(token not in word_to_id for token in row["tokens"])
            total += len(row["tokens"])
        truncated = sum(length > settings["neural_default_max_tokens"] for length in split_lengths)
        report["splits"][split] = {"word_lengths": length_statistics(split_lengths),
                                    "oov_token_ratio": unknown / total,
                                    "truncated_samples": truncated,
                                    "truncated_sample_ratio": truncated / len(split_lengths)}
    write_json(output_dir / "word_report.json", report)
    artifact_names = ["train.tokens.jsonl", "val.tokens.jsonl", "test.tokens.jsonl",
                      "neural_word_vocab.json", "word_report.json"]
    identity = {"source_data_version": manifest["data_version"], "settings": settings,
                "jieba_dictionary_sha256": file_sha256(Path(jieba.__file__).parent / "dict.txt"),
                "implementation_sha256": file_sha256(Path(__file__)),
                "artifacts_sha256": {name: file_sha256(output_dir / name) for name in artifact_names}}
    write_json(output_dir / "manifest.json", {**identity, "word_cache_version": canonical_sha256(identity)})
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="统一中文分词；神经网络词表仅由训练集建立")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "word_cache")
    arguments = parser.parse_args()
    build(arguments.data_dir, arguments.output)
