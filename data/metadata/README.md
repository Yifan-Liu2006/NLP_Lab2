# 公共数据版本快照

本目录保存**进入 Git** 的公共数据版本摘要，用于双方核对“是否是同一份数据”，不保存任何样本文本。
完整生成数据（`data/processed/`、`data/word_cache/`）被 `.gitignore` 排除，各自本地重建或从外部位置复制。

| 文件 | 来源 | 用途 |
| --- | --- | --- |
| `processed_manifest.json` | `data/processed/manifest.json` | 数据版本、源文件与产物 SHA256 |
| `label_mapping.json` | `data/processed/label_mapping.json` | 10 类标签与 ID 的固定映射 |
| `processed_data_report.json` | `data/processed/data_report.json` | 去重、类别与长度的审计明细 |
| `word_cache_manifest.json` | `data/word_cache/manifest.json` | 分词缓存版本及其绑定的数据版本 |
| `word_report.json` | `data/word_cache/word_report.json` | 词级长度、词表 OOV 与截断比例 |

## 版本标识

- 数据版本：`4441f960bbffa65d33a7f1c7ba315b704872a0a681da61d6e2a653f8293d1467`
- 分词缓存版本：`3bde9394469d1e11caffe3e8402d851d7bf7a4aa0a1f67fccf6559abf5568fe0`

## 重建与核对

原始语料目录为 `文本分类（新闻语料）/`（`cnews.train.txt`、`cnews.val.txt`、`cnews.test.txt`、`cnews.vocab.txt`）。

```bash
python -m pip install -r requirements-tokenizer.txt
python scripts/prepare_data.py
python scripts/build_word_cache.py
python scripts/verify_data.py --word-dir data/word_cache
```

A 端在 2026-12-03 独立重建一次，`data_version` 与分词缓存版本与本快照完全一致，说明与 B 端训练所用数据同源。
样本数：train 49,638／val 4,970／test 9,952。