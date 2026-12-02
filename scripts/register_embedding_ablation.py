import argparse
import shutil
from pathlib import Path

from common import ROOT, canonical_sha256, file_sha256, read_json, write_json


def register(manifest_path):
    manifest = read_json(manifest_path)
    identity = {key: value for key, value in manifest.items() if key != "embedding_version"}
    if canonical_sha256(identity) != manifest["embedding_version"]:
        raise ValueError("Embedding manifest identity is invalid")
    source = ROOT / manifest["source_file"]
    if file_sha256(source) != manifest["source_sha256"]:
        raise ValueError("Raw embedding source checksum mismatch")
    for name, expected in manifest["artifacts_sha256"].items():
        if file_sha256(manifest_path.parent / name) != expected:
            raise ValueError(f"Embedding artifact checksum mismatch: {name}")
    targets = []
    for family, first_id in (("textcnn", 2), ("bilstm", 5)):
        base = read_json(ROOT / "configs" / "neural" / f"{family}_random.json")
        if base["embedding_dimension"] != manifest["dimension"] or base["word_cache_version"] != manifest["word_cache_version"]:
            raise ValueError("External embedding dimension or vocabulary differs from registered baseline")
        for offset, trainable in enumerate((False, True)):
            mode = "trainable" if trainable else "frozen"
            config = {
                **base,
                "experiment_id": f"B{first_id + offset:02d}",
                "model_id": f"{family}_fasttext_{mode}_d300_l512",
                "description": f"Official fastText Wikipedia Chinese vectors, {mode}; validation-stage controlled ablation",
                "embedding_source": {
                    "resource_id": manifest["resource_id"],
                    "manifest": manifest_path.relative_to(ROOT).as_posix(),
                    "embedding_version": manifest["embedding_version"],
                    "source_sha256": manifest["source_sha256"],
                    "matrix_sha256": manifest["artifacts_sha256"]["matrix.npy"],
                },
                "embedding_trainable": trainable,
                "embedding_initialization": manifest["oov_initialization"],
                "embedding_oov_seed": manifest["oov_seed"],
                "external_resources": [{"name": manifest["resource_id"], "url": manifest["source_url"],
                                        "license": manifest["license"], "sha256": manifest["source_sha256"]}],
                "search_space": "same network and optimizer hyperparameters as random baseline; only embedding source/trainability changes",
            }
            target = ROOT / "configs" / "neural" / f"{family}_fasttext_{mode}.json"
            if target.exists():
                raise FileExistsError(f"Configuration already registered: {target}")
            targets.append((target, config))
    metadata = ROOT / "results" / "embedding_resources" / manifest["resource_id"]
    metadata.mkdir(parents=True, exist_ok=False)
    for name in ("manifest.json", "coverage.json"):
        shutil.copy2(manifest_path.parent / name, metadata / name)
    for target, config in targets:
        write_json(target, config)
        print(target.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Register four controlled embedding ablations before training")
    parser.add_argument("--manifest", type=Path, default=ROOT / "artifacts" / "embeddings" / "fasttext_wiki_zh_300d_s42" / "manifest.json")
    register(parser.parse_args().manifest)
