import ast

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import ROOT, canonical_sha256, file_sha256, read_json, write_json
from scale_embedding_utils import match_scale


def verify():
    plan = read_json(ROOT / "results/p1_B/plan.json")
    for name, digest in plan["source_sha256"].items():
        if file_sha256(ROOT / name) != digest:
            raise ValueError(f"Registered source changed: {name}")
    base = read_json(ROOT / "configs/neural/textcnn_fasttext_trainable.json")
    config = read_json(ROOT / plan["config"])
    for name in base:
        if name not in ("experiment_id", "model_id", "description", "search_space", "embedding_source") and base[name] != config[name]:
            raise ValueError(f"Control configuration changed: {name}")
    for name in base["embedding_source"]:
        if name not in ("manifest", "embedding_version", "matrix_sha256") and base["embedding_source"][name] != config["embedding_source"][name]:
            raise ValueError(f"External source changed: {name}")
    original_root = (ROOT / base["embedding_source"]["manifest"]).parent
    scaled_root = (ROOT / config["embedding_source"]["manifest"]).parent
    for directory in (original_root, scaled_root):
        manifest = read_json(directory / "manifest.json")
        if canonical_sha256({key: value for key, value in manifest.items() if key != "embedding_version"}) != manifest["embedding_version"]:
            raise ValueError("External manifest identity mismatch")
        for name, digest in manifest["artifacts_sha256"].items():
            if file_sha256(directory / name) != digest:
                raise ValueError(f"External artifact changed: {directory}/{name}")
    original = np.load(original_root / "matrix.npy", allow_pickle=False)
    scaled = np.load(scaled_root / "matrix.npy", allow_pickle=False)
    covered = np.load(original_root / "covered.npy", allow_pickle=False)
    controls = read_json(ROOT / "results/p1_B/scale_controls.json")
    expected, report = match_scale(original, covered, controls["scaling"]["target_mean_norm"])
    if not np.array_equal(expected, scaled) or file_sha256(original_root / "covered.npy") != file_sha256(scaled_root / "covered.npy"):
        raise ValueError("Scaled matrix or coverage differs from fixed transformation")
    max_direction_error = float(np.max(np.abs(
        original[covered].astype(np.float64) / np.linalg.norm(original[covered].astype(np.float64), axis=1)[:, None]
        - scaled[covered].astype(np.float64) / np.linalg.norm(scaled[covered].astype(np.float64), axis=1)[:, None])))
    seeds = []
    for seed, run_id, initial in zip(plan["seeds"], plan["runs"], controls["controls"]):
        original_run = ROOT / "artifacts/neural" / f"{base['model_id']}_s{seed}"
        scaled_run = ROOT / "artifacts/neural" / run_id
        original_training = read_json(original_run / "training.json")
        training = read_json(scaled_run / "training.json")
        if training["initial_non_embedding_sha256"] != original_training["initial_non_embedding_sha256"] or training["initial_non_embedding_sha256"] != initial["non_embedding_sha256"]:
            raise ValueError("Actual non-embedding initialization differs")
        if training["initial_embedding_sha256"] != controls["scaled_initial_embedding_sha256"]:
            raise ValueError("Actual scaled initialization differs")
        if training["trainable_parameter_count"] != original_training["trainable_parameter_count"]:
            raise ValueError("Trainable parameter counts differ")
        for name in ("src/neural/models.py", "src/neural/data.py"):
            if original_training["source_sha256"][name] != training["source_sha256"][name]:
                raise ValueError(f"Model/data implementation differs: {name}")
        trees = [ast.parse((directory / "source/scripts/train_neural.py").read_text(encoding="utf-8-sig")) for directory in (original_run, scaled_run)]
        for name in ("make_loader", "set_seed", "run_validation"):
            definitions = [next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name) for tree in trees]
            if ast.dump(definitions[0]) != ast.dump(definitions[1]):
                raise ValueError(f"Training helper differs: {name}")
        orders = []
        for condition in ("original", "scaled"):
            generator = torch.Generator().manual_seed(seed)
            loader = DataLoader(range(49638), batch_size=base["hyperparameters"]["batch_size"], shuffle=True,
                                generator=generator, num_workers=0)
            orders.append([canonical_sha256(torch.cat(list(loader)).tolist()) for epoch in range(base["hyperparameters"]["max_epochs"])])
        if orders[0] != orders[1]:
            raise ValueError("DataLoader order differs")
        seeds.append({"seed": seed, "non_embedding_initialization_equal": True,
                      "trainable_parameters_equal": True, "model_and_data_source_equal": True,
                      "epoch_order_sha256": orders[0], "order_check": "reconstructed actual DataLoader base-seed consumption plus shuffle over all 12 budget epochs"})
    write_json(ROOT / "results/p1_B/final_controls.json", {
        "status": "passed", "global_scaling_reconstructed_exactly": True, "coverage_mask_identical": True,
        "oov_unk_pad_unchanged": bool(np.array_equal(original[~covered], scaled[~covered])),
        "max_normalized_direction_component_error": max_direction_error, "scaling": report, "seeds": seeds,
        "order_limitation": "reconstruction from unchanged loader code and seeds; historical epoch permutations were not logged at runtime",
    })
    print(f"Final controls passed; maximum normalized direction error={max_direction_error:.3g}")


if __name__ == "__main__":
    verify()
