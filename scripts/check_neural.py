import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.neural.models import BiLSTM, TextCNN, build_model


def check():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    models = [
        TextCNN(20, 8, 3, channels=4, kernel_sizes=[3, 4, 5], dropout=0.0),
        BiLSTM(20, 8, 3, hidden_size=4, layers=1, dropout=0.0),
    ]
    input_ids = torch.tensor([[2, 3, 4, 0, 0], [5, 0, 0, 0, 0], [6, 7, 8, 9, 10]])
    lengths = torch.tensor([3, 1, 5])
    labels = torch.tensor([0, 1, 2])
    for model in models:
        model.eval()
        with torch.no_grad():
            batch_logits = model(input_ids, lengths)
            for index, length in enumerate(lengths.tolist()):
                alone = model(input_ids[index:index + 1, :length], lengths[index:index + 1])
                if not torch.allclose(batch_logits[index], alone[0], atol=1e-6):
                    raise AssertionError(f"Padding affects predictions: {type(model).__name__}, row {index}")
            extra_padding = nn.functional.pad(input_ids, (0, 8))
            if not torch.allclose(batch_logits, model(extra_padding, lengths), atol=1e-6):
                raise AssertionError(f"Extra right padding affects predictions: {type(model).__name__}")
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        initial_loss = nn.functional.cross_entropy(model(input_ids, lengths), labels).item()
        for _ in range(30):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(input_ids, lengths), labels)
            loss.backward()
            optimizer.step()
        final_loss = nn.functional.cross_entropy(model(input_ids, lengths), labels).item()
        if final_loss >= initial_loss * 0.5:
            raise AssertionError(f"Tiny training batch did not learn: {type(model).__name__}")
        if torch.count_nonzero(model.embedding.weight[0]).item() != 0:
            raise AssertionError("PAD embedding changed during training")
        print({"model": type(model).__name__, "padding_check": "passed", "training_check": "passed",
               "initial_loss": initial_loss, "final_loss": final_loss})

    for family in ("TextCNN", "BiLSTM"):
        weights = torch.rand(20, 8) - 0.5
        weights[0].zero_()
        parameters = {"channels": 4, "kernel_sizes": [3, 4, 5], "dropout": 0.0, "hidden_size": 4, "layers": 1}
        pair = []
        for trainable in (False, True):
            torch.manual_seed(42)
            config = {"model_family": family, "embedding_dimension": 8,
                      "embedding_trainable": trainable, "hyperparameters": parameters}
            pair.append(build_model(config, 20, 3, weights=weights))
        for name, value in pair[0].state_dict().items():
            if not torch.equal(value, pair[1].state_dict()[name]):
                raise AssertionError(f"Frozen/trainable initial states differ: {family}, {name}")
        for model in pair:
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
            optimizer.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(model(input_ids, lengths), labels).backward()
            optimizer.step()
        if not torch.equal(pair[0].embedding.weight, weights):
            raise AssertionError(f"Frozen external embeddings changed: {family}")
        if torch.equal(pair[1].embedding.weight, weights):
            raise AssertionError(f"Trainable external embeddings did not update: {family}")
        for model in pair:
            if torch.count_nonzero(model.embedding.weight[0]).item() != 0:
                raise AssertionError(f"External PAD embedding changed: {family}")
        print({"model": family, "external_pair_initialization": "identical",
               "frozen_update_check": "passed", "trainable_update_check": "passed"})


if __name__ == "__main__":
    check()
