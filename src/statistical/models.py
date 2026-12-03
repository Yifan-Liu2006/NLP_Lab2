"""A 端分类器构造。超参数全部来自配置，不含任何隐藏默认值以外的手工调整。"""

from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier


# 未调参基线（A01–A04）使用的固定超参数。决策树使用 sklearn 默认值。
BASELINE_HYPERPARAMETERS = {
    "nb": {"alpha": 1.0, "fit_prior": True},
    "dt": {"criterion": "gini", "max_depth": None, "min_samples_leaf": 1,
           "min_samples_split": 2, "random_state": 42},
}


def model_key(model_family):
    """把配置中的 model_family 映射到内部标识。"""
    name = model_family.lower()
    if name in ("multinomialnb", "nb"):
        return "nb"
    if name in ("decisiontree", "decisiontreeclassifier", "dt"):
        return "dt"
    raise ValueError(f"不支持的统计模型: {model_family}")


def build_classifier(model, hyperparameters):
    if model == "nb":
        return MultinomialNB(
            alpha=float(hyperparameters["alpha"]),
            fit_prior=bool(hyperparameters.get("fit_prior", True)),
        )
    if model == "dt":
        return DecisionTreeClassifier(
            criterion=str(hyperparameters.get("criterion", "gini")),
            max_depth=hyperparameters.get("max_depth"),
            min_samples_leaf=int(hyperparameters.get("min_samples_leaf", 1)),
            min_samples_split=int(hyperparameters.get("min_samples_split", 2)),
            random_state=int(hyperparameters.get("random_state", 42)),
        )
    raise ValueError(f"不支持的统计模型标识: {model}")