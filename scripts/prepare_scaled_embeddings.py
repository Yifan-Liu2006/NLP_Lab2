import copy
import shutil
from datetime import datetime, timezone

import numpy as np
import torch

from common import ROOT, canonical_sha256, file_sha256, read_json, write_json
from scale_embedding_utils import match_scale
from train_neural import build_model, load_external_embeddings, make_loader, set_seed, tensor_sha256, validate_inputs


def prepare():
    torch.set_num_threads(4)
    base = read_json(ROOT / "configs/neural/textcnn_fasttext_trainable.json")
    random_config = read_json(ROOT / "configs/neural/textcnn_random.json")
    word_dir = ROOT / "data/word_cache"
    data = validate_inputs(base, ROOT / "data/processed", word_dir)
    original, manifest = load_external_embeddings(base, ROOT, word_dir, read_json, file_sha256, canonical_sha256)
    matrix = original.numpy()
    source_dir = (ROOT / base["embedding_source"]["manifest"]).parent
    covered = np.load(source_dir / "covered.npy", allow_pickle=False)
    set_seed(42)
    reference = build_model(random_config, len(matrix), len(data["protocol"]["labels"]))
    target = float(np.linalg.norm(reference.embedding.weight.detach().numpy()[covered].astype(np.float64), axis=1).mean())
    scaled, report = match_scale(matrix, covered, target)
    report.update(reference_seed=42, reference_embedding_sha256=tensor_sha256(reference.embedding.weight),
                  reference="reconstructed pretraining random TextCNN embedding; covered rows only",
                  covered_rows=int(covered.sum()), uncovered_unchanged=True, pad_zero=True,
                  method="one positive global factor; float64 statistics and multiply, float32 output")
    output = ROOT / "artifacts/embeddings/fasttext_wiki_zh_300d_scaled_s42"
    if output.exists():
        raise FileExistsError("Scaled resource exists; do not overwrite registered resources")
    controls = []
    for seed in (42, 2026, 3407):
        set_seed(seed)
        original_model = build_model(base, len(matrix), 10, weights=original)
        state = torch.get_rng_state().clone()
        original_non_embedding = canonical_sha256({name: tensor_sha256(value) for name, value in original_model.state_dict().items() if name != "embedding.weight"})
        set_seed(seed)
        scaled_model = build_model(base, len(matrix), 10, weights=torch.from_numpy(scaled))
        scaled_non_embedding = canonical_sha256({name: tensor_sha256(value) for name, value in scaled_model.state_dict().items() if name != "embedding.weight"})
        previous = read_json(ROOT / "artifacts/neural" / f"{base['model_id']}_s{seed}/training.json")
        if original_non_embedding != scaled_non_embedding or original_non_embedding != previous["initial_non_embedding_sha256"]:
            raise AssertionError("Non-embedding initialization changed")
        if not torch.equal(state, torch.get_rng_state()):
            raise AssertionError("Initialization consumes different random streams")
        orders = []
        for model in (original_model, scaled_model):
            loader = make_loader(range(49638), base["hyperparameters"]["batch_size"], True, seed, 0)
            order = list(loader.sampler)
            orders.append(canonical_sha256(order))
        if orders[0] != orders[1]:
            raise AssertionError("Data order changed")
        controls.append({"seed": seed, "non_embedding_sha256": scaled_non_embedding,
                         "matches_historical_original": True, "cpu_rng_equal": True,
                         "first_epoch_sampler_order_sha256": orders[0]})
    output.mkdir(parents=True)
    np.save(output / "matrix.npy", scaled, allow_pickle=False)
    shutil.copy2(source_dir / "covered.npy", output / "covered.npy")
    coverage = read_json(source_dir / "coverage.json")
    norms = np.linalg.norm(scaled[covered].astype(np.float64), axis=1)
    coverage["covered_vector_l2_norm"] = {"mean": float(norms.mean()), "p50": float(np.quantile(norms, .5)), "p95": float(np.quantile(norms, .95))}
    coverage["scale_transformation"] = report
    write_json(output / "coverage.json", coverage)
    identity = {key: value for key, value in manifest.items() if key != "embedding_version"}
    identity.update(implementation_sha256=file_sha256(ROOT / "scripts/prepare_scaled_embeddings.py"),
                    matching="same exact coverage; global positive scaling of covered rows only",
                    parent_embedding_version=manifest["embedding_version"], scale_transformation=report,
                    artifacts_sha256={name: file_sha256(output / name) for name in ("matrix.npy", "covered.npy", "coverage.json")})
    scaled_manifest = {**identity, "embedding_version": canonical_sha256(identity)}
    write_json(output / "manifest.json", scaled_manifest)
    config = copy.deepcopy(base)
    config.update(experiment_id="B_P1_SCALE", model_id="textcnn_fasttext_scaled_trainable_d300_l512",
                  description="P1 fixed global fastText scale matching, trainable; other B03 settings fixed",
                  search_space="single training-only fixed scale factor; no score-based search")
    config["embedding_source"].update(manifest=(output / "manifest.json").relative_to(ROOT).as_posix(),
                                      embedding_version=scaled_manifest["embedding_version"], matrix_sha256=file_sha256(output / "matrix.npy"))
    config_path = ROOT / "configs/p1/textcnn_fasttext_scaled_trainable.json"
    if config_path.exists():
        raise FileExistsError("P1 configuration already exists")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(config_path, config)
    load_external_embeddings(config, ROOT, word_dir, read_json, file_sha256, canonical_sha256)
    plan_root = ROOT / "results/p1_B"
    plan_root.mkdir(parents=True, exist_ok=True)
    write_json(plan_root / "scale_resource_manifest.json", scaled_manifest)
    write_json(plan_root / "scale_controls.json", {"status": "passed", "scaling": report, "controls": controls,
               "covered_file_unchanged": file_sha256(output / "covered.npy") == file_sha256(source_dir / "covered.npy"),
               "scaled_initial_embedding_sha256": tensor_sha256(torch.from_numpy(scaled)),
               "base_config_sha256": canonical_sha256(base), "data_version": data["data_version"]})
    write_json(plan_root / "plan.json", {"registered_at_utc": datetime.now(timezone.utc).isoformat(),
               "purpose": "post-test-inspection P1 fixed-scale mechanism experiment", "seeds": [42, 2026, 3407],
               "config": config_path.relative_to(ROOT).as_posix(), "config_sha256": canonical_sha256(config),
               "data_version": data["data_version"], "word_cache_version": base["word_cache_version"],
               "source_sha256": {name: file_sha256(ROOT / name) for name in (
                   "scripts/train_neural.py", "scripts/test_neural.py", "scripts/prepare_scaled_embeddings.py",
                   "scripts/scale_embedding_utils.py", "src/neural/models.py", "src/neural/data.py", "src/neural/embeddings.py",
                   "scripts/evaluate.py", "scripts/common.py")},
               "comparisons": ["scaled minus original fastText", "scaled minus random"],
               "runs": [f"{config['model_id']}_s{seed}" for seed in (42, 2026, 3407)]})
    print(report, flush=True)


if __name__ == "__main__":
    prepare()
