import torch
from torch import nn
from torch.nn import functional
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def make_embedding(vocabulary_size, dimension, weights=None, trainable=True):
    embedding = nn.Embedding(vocabulary_size, dimension, padding_idx=0)
    with torch.no_grad():
        embedding.weight.uniform_(-0.05, 0.05)
        if weights is not None:
            if tuple(weights.shape) != (vocabulary_size, dimension):
                raise ValueError("Embedding dimensions do not match vocabulary and configuration")
            embedding.weight.copy_(weights)
        embedding.weight[0].zero_()
    embedding.weight.requires_grad_(trainable)
    return embedding


class TextCNN(nn.Module):
    def __init__(self, vocabulary_size, dimension, label_count, channels, kernel_sizes, dropout,
                 weights=None, trainable=True):
        super().__init__()
        self.embedding = make_embedding(vocabulary_size, dimension, weights, trainable)
        self.convolutions = nn.ModuleList([
            nn.Conv1d(dimension, channels, kernel_size) for kernel_size in kernel_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(channels * len(kernel_sizes), label_count)

    def forward(self, input_ids, lengths):
        embedded = self.embedding(input_ids).transpose(1, 2)
        pooled = []
        for convolution in self.convolutions:
            kernel_size = convolution.kernel_size[0]
            padded = functional.pad(embedded, (0, max(0, kernel_size - embedded.shape[2])))
            features = functional.relu(convolution(padded))
            valid_windows = (lengths.to(features.device) - kernel_size + 1).clamp(min=1)
            positions = torch.arange(features.shape[2], device=features.device)
            mask = positions.unsqueeze(0) >= valid_windows.unsqueeze(1)
            pooled.append(features.masked_fill(mask.unsqueeze(1), -torch.inf).amax(dim=2))
        return self.classifier(self.dropout(torch.cat(pooled, dim=1)))


class BiLSTM(nn.Module):
    def __init__(self, vocabulary_size, dimension, label_count, hidden_size, layers, dropout,
                 weights=None, trainable=True):
        super().__init__()
        self.embedding = make_embedding(vocabulary_size, dimension, weights, trainable)
        self.encoder = nn.LSTM(dimension, hidden_size, num_layers=layers, batch_first=True,
                               bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, label_count)

    def forward(self, input_ids, lengths):
        embedded = self.embedding(input_ids)
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        encoded, _ = self.encoder(packed)
        padded, _ = pad_packed_sequence(encoded, batch_first=True)
        positions = torch.arange(padded.shape[1], device=padded.device)
        mask = positions.unsqueeze(0) >= lengths.to(padded.device).unsqueeze(1)
        pooled = padded.masked_fill(mask.unsqueeze(2), -torch.inf).amax(dim=1)
        return self.classifier(self.dropout(pooled))


def build_model(config, vocabulary_size, label_count, weights=None):
    parameters = config["hyperparameters"]
    common = {
        "vocabulary_size": vocabulary_size,
        "dimension": config["embedding_dimension"],
        "label_count": label_count,
        "dropout": parameters["dropout"],
        "weights": weights,
        "trainable": config["embedding_trainable"],
    }
    if config["model_family"] == "TextCNN":
        return TextCNN(**common, channels=parameters["channels"], kernel_sizes=parameters["kernel_sizes"])
    if config["model_family"] == "BiLSTM":
        return BiLSTM(**common, hidden_size=parameters["hidden_size"], layers=parameters["layers"])
    raise ValueError(f"Unsupported model: {config['model_family']}")
