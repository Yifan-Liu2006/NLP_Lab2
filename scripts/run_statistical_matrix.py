"""A 端统计模型实验矩阵编排。

修订流程：默认只做验证；显式冻结后才允许单独执行测试。
历史测试在部分选择阶段已经生成，不能追溯性称为严格隔离。

1. A01–A04 未调参基线，用验证集比较 Count／TF-IDF，选定固定表示 R；
2. 在 R 上做预先登记的超参数搜索（NB alpha；DT max_depth×min_samples_leaf），仅验证集；
3. 冻结每个模型的最佳超参数，生成筛选消融（无筛选／词频 top-K／卡方 top-K，K=2k..20k）；
4. 扩展：ANOVA F／文档频率筛选（K=5000 单点对照）；
5. 训练规模学习曲线（10%／30%，100% 复用全量配置）；
6. --stage freeze 锁定配置和模型；--stage test --confirm-test 评价测试集；
7. 归档 results/shared_runs、写 experiment_registry_A.csv、生成 summary.csv。

用法::

    python scripts/run_statistical_matrix.py --workspace artifacts/new_matrix --stage all
    python scripts/run_statistical_matrix.py --workspace artifacts/new_matrix --stage freeze
    python scripts/run_statistical_matrix.py --workspace artifacts/new_matrix --stage test --confirm-test
"""

import argparse
import csv
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from common import ROOT, canonical_sha256, file_sha256, read_json, write_json

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import train_statistical as ts

CONFIG_DIR = ROOT / "configs" / "statistical"
SEARCH_DIR = CONFIG_DIR / "search"
RUN_ROOT = ROOT / "results" / "runs"
SHARED_ROOT = ROOT / "results" / "shared_runs"
RECORD_DIR = ROOT / "results" / "statistical_runs"
SELECTED_TERMS_DIR = ROOT / "results" / "feature_selection"
STATE_PATH = CONFIG_DIR / "matrix_state.json"
LOG_PATH = ROOT / "results" / "statistical_matrix_log.jsonl"
ARTIFACT_DIR = ROOT / "artifacts" / "statistical"
PREDICTION_DIR = ROOT / "results" / "predictions"
FREEZE_PATH = CONFIG_DIR / "test_freeze.json"
REGISTRY_PATH = ROOT / "results" / "experiment_registry_A.csv"
SUMMARY_PATH = ROOT / "results" / "summary.csv"
SEARCH_LOG_PATH = ROOT / "results" / "statistical_search_log.csv"

SEED = 42
REPRESENTATIONS = ("count", "tfidf")
FEATURE_COUNTS = (2000, 5000, 10000, 20000)
EXTRA_SELECTIONS = ("f_classif", "doc_freq")
EXTRA_K = 5000

BASELINE_HYPERPARAMETERS = {
    "nb": {"alpha": 1.0, "fit_prior": True},
    "dt": {"criterion": "gini", "max_depth": None, "min_samples_leaf": 1,
           "min_samples_split": 2, "random_state": 42},
}
NB_ALPHAS = (0.1, 0.3, 0.5, 1.0, 2.0)
DT_DEPTHS = (20, 40, None)
DT_LEAVES = (1, 2, 5)

MODEL_FAMILY = {"nb": "MultinomialNB", "dt": "DecisionTreeClassifier"}
REPRESENTATION_TEXT = {
    "count": "CountVectorizer over public jieba tokens (min_df=2, no lowercase, no re-tokenization)",
    "tfidf": ("TfidfVectorizer over public jieba tokens "
              "(min_df=2, l2 norm, smooth_idf, sublinear_tf=false)"),
}
SELECTION_TEXT = {None: "none", "frequency": "frequency_topk", "chi2": "chi2_topk",
                  "f_classif": "anova_f_topk", "doc_freq": "document_frequency_topk"}

SHARED_CACHE = {}


def log(event, **payload):
    entry = {"time": datetime.now(timezone.utc).isoformat(), "event": event, **payload}
    with LOG_PATH.open("a", encoding="utf-8") as target:
        target.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
    print(json.dumps(entry, ensure_ascii=False, default=str), flush=True)


def config_path(model_id, search=False):
    return (SEARCH_DIR if search else CONFIG_DIR) / f"{model_id}.json"


def make_config(model_id, experiment_id, key, representation, hyperparameters,
                selection=None, feature_count=None, training_fraction=1.0,
                description="", record_selected_terms=False, search_space=""):
    return {
        "owner": "A",
        "experiment_id": experiment_id,
        "model_id": model_id,
        "description": description,
        "model_family": MODEL_FAMILY[key],
        "training_fraction": training_fraction,
        "representation": representation,
        "input_representation": REPRESENTATION_TEXT[representation],
        "min_df": 2,
        "feature_selection": selection,
        "feature_count": feature_count,
        "record_selected_terms": record_selected_terms,
        "word_cache_version": read_json(ROOT / "data" / "word_cache" / "manifest.json")["word_cache_version"],
        "embedding_source": None,
        "embedding_dimension": None,
        "embedding_trainable": None,
        "max_tokens": None,
        "truncation": None,
        "pretrained_model_revision": None,
        "hyperparameters": hyperparameters,
        "selection_metric": "validation macro_f1",
        "selected_checkpoint_rule": None,
        "seed_policy": "deterministic model; seed 42 recorded by evaluate.py",
        "external_resources": [],
        "search_space": search_space,
    }


def write_config(path, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = read_json(path)
        if canonical_sha256(existing) != canonical_sha256(config):
            raise ValueError(f"配置已存在且内容不同，拒绝覆盖: {path}")
        return path
    write_json(path, config)
    return path


def run_config(path, splits=("val",), force=False):
    """训练并按需评价；已完成的运行直接复用。"""
    if tuple(splits) != ("val",):
        raise ValueError("选择阶段只能评价 val")
    if FREEZE_PATH.exists():
        raise ValueError("配置已冻结，不能继续选择或训练；新实验请使用新的 --workspace")
    config = read_json(path)
    model_id = config["model_id"]
    run_ids = {split: f"{model_id}_s{SEED}_{split}" for split in splits}
    record_path = RECORD_DIR / f"{model_id}.json"
    if record_path.exists() and force:
        raise FileExistsError("不允许 --force 覆盖历史训练，请使用新的 --workspace")
    if record_path.exists():
        complete = all((RUN_ROOT / run_ids[split] / "metrics.json").exists() for split in splits)
        if complete:
            return (read_json(record_path),
                    {split: read_json(RUN_ROOT / run_ids[split] / "metrics.json")["metrics"]
                     for split in splits})
    if record_path.exists() or any((RUN_ROOT / run_id).exists() for run_id in run_ids.values()):
        raise FileExistsError("发现不完整的既有运行，请使用新的 --workspace")
    record = ts.run(path, ROOT / "data" / "processed", ROOT / "data" / "word_cache",
                    PREDICTION_DIR, RECORD_DIR, SEED, True, RUN_ROOT,
                    splits, shared=SHARED_CACHE, selected_terms_dir=SELECTED_TERMS_DIR,
                    artifact_dir=ARTIFACT_DIR)
    metrics = {split: read_json(RUN_ROOT / run_ids[split] / "metrics.json")["metrics"]
               for split in splits}
    return record, metrics


def load_state():
    return read_json(STATE_PATH) if STATE_PATH.exists() else {}


def save_state(**updates):
    state = load_state()
    state.update(updates)
    write_json(STATE_PATH, state)
    return state


def stage_baseline(force):
    baselines = {}
    for key in ("nb", "dt"):
        for representation in REPRESENTATIONS:
            experiment = {"nb": "A01", "dt": "A03"}[key]
            if representation == "tfidf":
                experiment = {"nb": "A02", "dt": "A04"}[key]
            model_id = f"{key}_{representation}_full_default"
            write_config(config_path(model_id), make_config(
                model_id, experiment, key, representation,
                dict(BASELINE_HYPERPARAMETERS[key]),
                description=f"未调参基线：{MODEL_FAMILY[key]} + {representation}，min_df=2，无特征筛选",
                search_space="single un-tuned baseline configuration"))
            started = time.perf_counter()
            record, metrics = run_config(config_path(model_id), ("val",), force)
            baselines[model_id] = {"model": key, "representation": representation,
                                   "metrics": metrics, "record": record}
            log("baseline_done", model_id=model_id, val_macro_f1=metrics["val"]["macro_f1"],
                val_accuracy=metrics["val"]["accuracy"],
                candidate_features=record["candidate_features"],
                fit_seconds=record["timings"]["fit_seconds"],
                wall_seconds=time.perf_counter() - started)
    table = []
    for representation in REPRESENTATIONS:
        scores = [payload["metrics"]["val"]["macro_f1"] for payload in baselines.values()
                  if payload["representation"] == representation]
        table.append({"representation": representation,
                      "best_val_macro_f1": max(scores) if scores else None})
    selected = max(REPRESENTATIONS,
                   key=lambda rep: (max(p["metrics"]["val"]["macro_f1"]
                                        for p in baselines.values()
                                        if p["representation"] == rep),
                                    -REPRESENTATIONS.index(rep)))
    log("representation_selected", table=table, selected=selected)
    save_state(representation=selected, baseline_table=table,
               baselines={name: {"model": payload["model"],
                                 "representation": payload["representation"],
                                 "val_macro_f1": payload["metrics"]["val"]["macro_f1"]}
                          for name, payload in baselines.items()})


def stage_search(force):
    representation = load_state()["representation"]
    points = []
    for alpha in NB_ALPHAS:
        hyperparameters = {"alpha": alpha, "fit_prior": True}
        model_id = f"search_nb_alpha{alpha:g}"
        write_config(config_path(model_id, search=True), make_config(
            model_id, "A07", "nb", representation, hyperparameters,
            description=f"超参数搜索点：MultinomialNB alpha={alpha:g}，{representation}，无筛选",
            search_space="alpha in {0.1, 0.3, 0.5, 1.0, 2.0}"))
        record, metrics = run_config(config_path(model_id, search=True), ("val",), force)
        points.append({"model": "nb", "model_id": model_id,
                       "hyperparameters": hyperparameters,
                       "val_macro_f1": metrics["val"]["macro_f1"],
                       "fit_seconds": record["timings"]["fit_seconds"]})
        log("search_point_done", model_id=model_id, val_macro_f1=metrics["val"]["macro_f1"])
    for depth in DT_DEPTHS:
        for leaf in DT_LEAVES:
            hyperparameters = {"criterion": "gini", "max_depth": depth,
                               "min_samples_leaf": leaf, "min_samples_split": 2,
                               "random_state": 42}
            depth_text = "None" if depth is None else str(depth)
            model_id = f"search_dt_d{depth_text}_l{leaf}"
            write_config(config_path(model_id, search=True), make_config(
                model_id, "A07", "dt", representation, hyperparameters,
                description=(f"超参数搜索点：DecisionTree max_depth={depth_text}、"
                             f"min_samples_leaf={leaf}，{representation}，无筛选"),
                search_space=("max_depth in {20, 40, None}; min_samples_leaf in {1, 2, 5}; "
                              "criterion=gini")))
            record, metrics = run_config(config_path(model_id, search=True), ("val",), force)
            points.append({"model": "dt", "model_id": model_id,
                           "hyperparameters": hyperparameters,
                           "val_macro_f1": metrics["val"]["macro_f1"],
                           "fit_seconds": record["timings"]["fit_seconds"]})
            log("search_point_done", model_id=model_id, val_macro_f1=metrics["val"]["macro_f1"])

    def simplicity(point):
        hyperparameters = point["hyperparameters"]
        if point["model"] == "nb":
            return (abs(hyperparameters["alpha"] - 1.0),)
        depth = hyperparameters["max_depth"]
        return (float("inf") if depth is None else float(depth),
                -float(hyperparameters["min_samples_leaf"]))

    frozen = {}
    for model in ("nb", "dt"):
        candidates = [point for point in points if point["model"] == model]
        # 同分时按“更简单配置”选：NB 取 alpha 最接近 1.0；DT 取更浅、叶子更大。
        best = sorted(candidates,
                      key=lambda point: (-point["val_macro_f1"], simplicity(point)))[0]
        frozen[model] = {"model_id": best["model_id"],
                         "hyperparameters": best["hyperparameters"],
                         "val_macro_f1": best["val_macro_f1"]}
        log("hyperparameters_frozen", model=model, model_id=best["model_id"],
            hyperparameters=best["hyperparameters"], val_macro_f1=best["val_macro_f1"])
    save_state(frozen=frozen, search_table=points)
    write_search_log(points)


def stage_ablation(force):
    state = load_state()
    representation = state["representation"]
    frozen = state["frozen"]
    rows = {}
    for model in ("nb", "dt"):
        hyperparameters = frozen[model]["hyperparameters"]
        search_space = f"{json.dumps(hyperparameters, ensure_ascii=False)}; single frozen setting"
        model_rows = []
        none_id = f"{model}_{representation}_full"
        write_config(config_path(none_id), make_config(
            none_id, "A05", model, representation, dict(hyperparameters),
            selection=None, feature_count=None,
            description=(f"{MODEL_FAMILY[model]} 冻结超参数 + {representation}，"
                         "无特征筛选（候选特征全部使用）"),
            record_selected_terms=True, search_space=search_space))
        record, metrics = run_config(config_path(none_id), ("val",), force)
        model_rows.append({"model_id": none_id, "selection": "none", "k": "",
                           "val_macro_f1": metrics["val"]["macro_f1"],
                           "val_accuracy": metrics["val"]["accuracy"],
                           "actual_features": record["selection"]["actual_feature_count"],
                           "fit_seconds": record["timings"]["fit_seconds"]})
        log("ablation_done", model_id=none_id, selection="none",
            val_macro_f1=metrics["val"]["macro_f1"])
        for selection in ("frequency", "chi2"):
            experiment = "A05" if selection == "frequency" else "A06"
            for k in FEATURE_COUNTS:
                model_id = f"{model}_{representation}_{selection}_k{k}"
                write_config(config_path(model_id), make_config(
                    model_id, experiment, model, representation, dict(hyperparameters),
                    selection=selection, feature_count=k,
                    description=(f"{MODEL_FAMILY[model]} 冻结超参数 + {representation} + "
                                 f"{SELECTION_TEXT[selection]} K={k}"),
                    record_selected_terms=(k == 5000), search_space=search_space))
                record, metrics = run_config(config_path(model_id), ("val",), force)
                model_rows.append({"model_id": model_id, "selection": selection, "k": k,
                                   "val_macro_f1": metrics["val"]["macro_f1"],
                                   "val_accuracy": metrics["val"]["accuracy"],
                                   "actual_features": record["selection"]["actual_feature_count"],
                                   "fit_seconds": record["timings"]["fit_seconds"]})
                log("ablation_done", model_id=model_id, selection=selection, k=k,
                    val_macro_f1=metrics["val"]["macro_f1"])
        rows[model] = model_rows
    save_state(ablation_table=rows)


def stage_extras(force):
    state = load_state()
    representation = state["representation"]
    frozen = state["frozen"]
    rows = []
    for model in ("nb", "dt"):
        hyperparameters = frozen[model]["hyperparameters"]
        for selection in EXTRA_SELECTIONS:
            model_id = f"{model}_{representation}_{selection}_k{EXTRA_K}"
            write_config(config_path(model_id), make_config(
                model_id, "A09", model, representation, dict(hyperparameters),
                selection=selection, feature_count=EXTRA_K,
                description=(f"{MODEL_FAMILY[model]} 冻结超参数 + {representation} + "
                             f"{SELECTION_TEXT[selection]} K={EXTRA_K}（扩展单点对照）"),
                record_selected_terms=True,
                search_space=f"{json.dumps(hyperparameters, ensure_ascii=False)}; single frozen setting"))
            record, metrics = run_config(config_path(model_id), ("val",), force)
            rows.append({"model_id": model_id, "model": model, "selection": selection,
                         "val_macro_f1": metrics["val"]["macro_f1"],
                         "actual_features": record["selection"]["actual_feature_count"]})
            log("extra_filter_done", model_id=model_id, selection=selection,
                val_macro_f1=metrics["val"]["macro_f1"])
    save_state(extra_table=rows)


def stage_learning(force):
    state = load_state()
    representation = state["representation"]
    rows = []
    for model in ("nb", "dt"):
        candidates = [read_json(path) for path in sorted(CONFIG_DIR.glob(f"{model}_{representation}_*.json"))
                      if float(read_json(path).get("training_fraction", 1)) == 1.0]
        scored = []
        for config in candidates:
            metrics_path = RUN_ROOT / f"{config['model_id']}_s{SEED}_val" / "metrics.json"
            if metrics_path.exists():
                scored.append((config, read_json(metrics_path)["metrics"]["macro_f1"]))
        base_config, base_f1 = max(scored, key=lambda pair: pair[1])
        log("learning_curve_base", model=model, model_id=base_config["model_id"],
            val_macro_f1=base_f1)
        for fraction in (0.1, 0.3):
            model_id = f"{base_config['model_id']}_train{int(fraction * 100)}"
            write_config(config_path(model_id), make_config(
                model_id, "A08", model, representation, dict(base_config["hyperparameters"]),
                selection=base_config["feature_selection"],
                feature_count=base_config["feature_count"], training_fraction=fraction,
                description=(f"学习曲线：{base_config['model_id']} 在固定 {int(fraction * 100)}% "
                             "分层子集上重新拟合词表、IDF 与特征选择"),
                record_selected_terms=True,
                search_space=f"derived from {base_config['model_id']}"))
            record, metrics = run_config(config_path(model_id), ("val",), force)
            rows.append({"model_id": model_id, "base": base_config["model_id"],
                         "fraction": fraction,
                         "training_samples": record["training_samples"],
                         "candidate_features": record["candidate_features"],
                         "val_macro_f1": metrics["val"]["macro_f1"]})
            log("learning_curve_done", model_id=model_id, fraction=fraction,
                training_samples=record["training_samples"],
                val_macro_f1=metrics["val"]["macro_f1"])
    save_state(learning_table=rows)


def stage_freeze(force=False):
    """在测试前锁定正式配置、验证结果和已训练模型，不接触测试成绩。"""
    if FREEZE_PATH.exists():
        raise FileExistsError("冻结清单已存在，拒绝覆盖")
    entries = []
    best = {}
    for path in sorted(CONFIG_DIR.glob("*.json")):
        config = read_json(path)
        if "model_id" not in config:
            continue
        model_id = config["model_id"]
        record_path = RECORD_DIR / f"{model_id}.json"
        val_path = RUN_ROOT / f"{model_id}_s{SEED}_val" / "metrics.json"
        record, val = read_json(record_path), read_json(val_path)
        digest = canonical_sha256(config)
        if record["config_sha256"] != digest or val["metadata"]["config_sha256"] != digest:
            raise ValueError(f"配置与验证产物不一致: {model_id}")
        if "model_artifact" not in record:
            raise ValueError("历史运行无保存模型，不能伪造冻结记录；请使用新的 --workspace 重跑")
        artifact = ROOT / record["model_artifact"]
        if file_sha256(artifact) != record["model_artifact_sha256"]:
            raise ValueError(f"模型摘要不一致: {model_id}")
        score = val["metrics"]["macro_f1"]
        entries.append({"model_id": model_id, "config": str(path.relative_to(ROOT)),
                        "config_sha256": digest, "validation": str(val_path.relative_to(ROOT)),
                        "validation_sha256": file_sha256(val_path), "val_macro_f1": score,
                        "artifact": record["model_artifact"],
                        "artifact_sha256": record["model_artifact_sha256"],
                        "data_version": record["data_version"],
                        "word_cache_version": record["word_cache_version"]})
        if float(config["training_fraction"]) == 1:
            family = config["model_family"]
            # 稳定同分规则：较少特征优先，再按 model_id。
            rank = (-score, config.get("feature_count") or float("inf"), model_id)
            if family not in best or rank < best[family][0]:
                best[family] = (rank, model_id)
    if not entries:
        raise ValueError("没有已完成验证的正式配置")
    payload = {"policy": "validation-only selection; saved-model test; no overwrite",
               "created_at_utc": datetime.now(timezone.utc).isoformat(), "seed": SEED,
               "best_by_validation": {key: value[1] for key, value in best.items()},
               "entries": entries}
    write_json(FREEZE_PATH, {**payload, "freeze_sha256": canonical_sha256(payload)})
    log("test_plan_frozen", configurations=len(entries))


def stage_test(force=False):
    if force:
        raise ValueError("测试阶段禁止 --force")
    freeze = read_json(FREEZE_PATH)
    if freeze["seed"] != SEED:
        raise ValueError("冻结清单与当前训练种子不一致")
    if canonical_sha256({key: value for key, value in freeze.items() if key != "freeze_sha256"}) != freeze["freeze_sha256"]:
        raise ValueError("冻结清单摘要不一致")
    evaluated = 0
    for entry in freeze["entries"]:
        config_file = ROOT / entry["config"]
        if canonical_sha256(read_json(config_file)) != entry["config_sha256"]:
            raise ValueError("冻结后的配置已改变")
        if file_sha256(ROOT / entry["validation"]) != entry["validation_sha256"]:
            raise ValueError("冻结后的验证成绩已改变")
        artifact = ROOT / entry["artifact"]
        if file_sha256(artifact) != entry["artifact_sha256"]:
            raise ValueError("冻结后的模型已改变")
        run_id = f"{entry['model_id']}_s{SEED}_test"
        output = RUN_ROOT / run_id / "metrics.json"
        receipt = RUN_ROOT / run_id / "freeze_receipt.json"
        if output.exists():
            if not receipt.exists() or read_json(receipt)["freeze_sha256"] != freeze["freeze_sha256"]:
                raise ValueError("已有测试结果不属于本冻结清单")
            if file_sha256(output) != read_json(receipt)["metrics_sha256"]:
                raise ValueError("已完成的测试结果被修改")
            if file_sha256(RUN_ROOT / run_id / "scored_predictions.csv") != read_json(receipt)["predictions_sha256"]:
                raise ValueError("已完成的测试预测被修改")
            continue
        ts.predict_saved(config_file, artifact, entry["artifact_sha256"],
                         ROOT / "data" / "processed", ROOT / "data" / "word_cache",
                         PREDICTION_DIR, RUN_ROOT, SEED)
        write_json(receipt, {"freeze_sha256": freeze["freeze_sha256"],
                            "metrics_sha256": file_sha256(output),
                            "predictions_sha256": file_sha256(
                                RUN_ROOT / run_id / "scored_predictions.csv")})
        evaluated += 1
    log("test_evaluation_done", evaluated=evaluated)


def stage_collect():
    copied = 0
    for run_dir in sorted(RUN_ROOT.glob("*")):
        if not run_dir.is_dir() or "search" in run_dir.name or "sweep" in run_dir.name:
            continue
        if not (run_dir / "metrics.json").exists():
            continue
        target = SHARED_ROOT / run_dir.name
        target.mkdir(parents=True, exist_ok=True)
        for name in ("metrics.json", "per_class.csv", "confusion_matrix.csv"):
            shutil.copyfile(run_dir / name, target / name)
        copied += 1
    log("shared_runs_collected", runs=copied)
    registry_path = REGISTRY_PATH
    write_registry(registry_path, build_registry())
    log("registry_written", path=str(registry_path))
    from summarize_results import summarize
    summarize(SHARED_ROOT, SUMMARY_PATH)
    log("summary_written", path=str(SUMMARY_PATH))


def write_search_log(points):
    path = SEARCH_LOG_PATH
    with path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["model", "search_point", "hyperparameters", "val_macro_f1", "fit_seconds"])
        for point in points:
            writer.writerow([point["model"], point["model_id"],
                             json.dumps(point["hyperparameters"], ensure_ascii=False),
                             point["val_macro_f1"], point["fit_seconds"]])


def build_registry():
    rows = []
    for config_file in sorted(CONFIG_DIR.glob("*.json")):
        if config_file in (STATE_PATH, FREEZE_PATH):
            continue
        config = read_json(config_file)
        model_id = config["model_id"]
        val_path = RUN_ROOT / f"{model_id}_s{SEED}_val" / "metrics.json"
        test_path = RUN_ROOT / f"{model_id}_s{SEED}_test" / "metrics.json"
        status = "planned"
        val_f1 = ""
        test_f1 = ""
        if val_path.exists():
            status = "validation_completed"
            val_f1 = f"{read_json(val_path)['metrics']['macro_f1']:.6f}"
        if test_path.exists():
            status = "test_completed_seed42"
            test_f1 = f"{read_json(test_path)['metrics']['macro_f1']:.6f}"
        rows.append({
            "experiment_id": config.get("experiment_id"),
            "owner": "A",
            "model": config["model_family"],
            "representation": config["representation"],
            "feature_selection": config.get("feature_selection") or "none",
            "feature_count": config.get("feature_count") or "",
            "training_fraction": config.get("training_fraction"),
            "status": status,
            "config": config_file.relative_to(ROOT).as_posix(),
            "completed_run_ids": ";".join(
                name for name in (f"{model_id}_s{SEED}_val", f"{model_id}_s{SEED}_test")
                if (RUN_ROOT / name).exists()),
            "val_macro_f1": val_f1,
            "test_macro_f1": test_f1,
        })
    return rows


def write_registry(path, rows):
    fields = ["experiment_id", "owner", "model", "representation", "feature_selection",
              "feature_count", "training_fraction", "status", "config", "completed_run_ids",
              "val_macro_f1", "test_macro_f1"]
    with path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


STAGES = {"baseline": stage_baseline, "search": stage_search, "ablation": stage_ablation,
          "extras": stage_extras, "learning": stage_learning, "test": stage_test,
          "freeze": stage_freeze,
          "collect": lambda force=None: stage_collect()}


def configure_workspace(path):
    """新实验使用仓库内独立目录，既有记录与配置保持原样。"""
    global CONFIG_DIR, SEARCH_DIR, RUN_ROOT, SHARED_ROOT, RECORD_DIR, SELECTED_TERMS_DIR
    global STATE_PATH, LOG_PATH, ARTIFACT_DIR, PREDICTION_DIR, FREEZE_PATH
    global REGISTRY_PATH, SUMMARY_PATH, SEARCH_LOG_PATH
    path = path.resolve()
    path.relative_to(ROOT)
    CONFIG_DIR, RUN_ROOT = path / "configs", path / "runs"
    SEARCH_DIR, SHARED_ROOT = CONFIG_DIR / "search", path / "shared_runs"
    RECORD_DIR, SELECTED_TERMS_DIR = path / "records", path / "selected_terms"
    STATE_PATH, LOG_PATH = CONFIG_DIR / "matrix_state.json", path / "matrix_log.jsonl"
    ARTIFACT_DIR, PREDICTION_DIR = path / "models", path / "predictions"
    FREEZE_PATH = CONFIG_DIR / "test_freeze.json"
    REGISTRY_PATH, SUMMARY_PATH = path / "registry.csv", path / "summary.csv"
    SEARCH_LOG_PATH = path / "search_log.csv"
    path.mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description="A 端统计模型实验矩阵编排")
    parser.add_argument("--stage", default="all", choices=("all", *STAGES))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--workspace", type=Path,
                        help="仓库内新实验目录，例如 artifacts/statistical_p0_v1；不覆盖历史结果")
    parser.add_argument("--confirm-test", action="store_true",
                        help="仅 --stage test 可用；确认按冻结清单执行测试")
    arguments = parser.parse_args()
    if arguments.workspace:
        configure_workspace(arguments.workspace)
    if arguments.stage == "test" and not arguments.confirm_test:
        parser.error("测试需要 --confirm-test 和事先生成的冻结清单")
    if arguments.confirm_test and arguments.stage != "test":
        parser.error("--confirm-test 仅用于 --stage test")
    if FREEZE_PATH.exists() and arguments.stage not in ("test", "collect"):
        parser.error("工作区已经冻结；禁止继续改配置或训练")
    order = ("baseline", "search", "ablation", "extras", "learning", "collect")
    stages = order if arguments.stage == "all" else (arguments.stage,)
    log("start", stages=stages, force=arguments.force,
        data_version=read_json(ROOT / "data" / "processed" / "manifest.json")["data_version"])
    for name in stages:
        started = time.perf_counter()
        log("stage_start", stage=name)
        STAGES[name](arguments.force)
        log("stage_end", stage=name, wall_seconds=time.perf_counter() - started)
    log("done")


if __name__ == "__main__":
    main()
