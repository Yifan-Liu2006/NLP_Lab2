import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch import nn
from torch.utils.data import Dataset
from transformers import AutoModel, AutoTokenizer


def load_tokenizer(path):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None or tokenizer.eos_token_id is None:
        raise ValueError("The registered tokenizer must define PAD and EOS")
    tokenizer.padding_side = "right"
    tokenizer.truncation_side = "right"
    return tokenizer


class QwenNewsDataset(Dataset):
    def __init__(self, rows, tokenizer, max_tokens):
        if max_tokens < 2:
            raise ValueError("max_tokens must reserve a text token and an EOS")
        self.sample_ids = [row["sample_id"] for row in rows]
        self.labels = np.array([row["label_id"] for row in rows], dtype=np.int64)
        self.sequences = []
        lengths = []
        for offset in range(0, len(rows), 128):
            encoded = tokenizer([row["text"] for row in rows[offset:offset + 128]],
                                add_special_tokens=False, truncation=False, return_attention_mask=False)["input_ids"]
            for tokens in encoded:
                if not tokens:
                    raise ValueError("Empty native token sequence")
                lengths.append(len(tokens) + 1)
                self.sequences.append(tokens[:max_tokens - 1] + [tokenizer.eos_token_id])
        self.pad_token_id = tokenizer.pad_token_id
        self.statistics = {
            "samples": len(rows), "max_tokens_including_eos": max_tokens,
            "native_length_including_eos_p50": float(np.quantile(lengths, 0.5)),
            "native_length_including_eos_p95": float(np.quantile(lengths, 0.95)),
            "native_length_including_eos_max": max(lengths),
            "truncated_samples": sum(length > max_tokens for length in lengths),
            "truncated_sample_ratio": sum(length > max_tokens for length in lengths) / len(lengths),
            "kept_tokens_including_eos": sum(map(len, self.sequences)),
            "definition": "Native tokenizer, no chat template or BOS; text prefix plus one EOS; right padding",
        }

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        return self.sequences[index], int(self.labels[index]), index


class QwenCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, batch):
        width = max(len(item[0]) for item in batch)
        width = ((width + 7) // 8) * 8
        input_ids = torch.full((len(batch), width), self.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(input_ids)
        for index, (tokens, _, _) in enumerate(batch):
            input_ids[index, :len(tokens)] = torch.tensor(tokens, dtype=torch.long)
            mask[index, :len(tokens)] = 1
        labels = torch.tensor([item[1] for item in batch], dtype=torch.long)
        indices = torch.tensor([item[2] for item in batch], dtype=torch.long)
        return input_ids, mask, labels, indices


class QwenClassifier(nn.Module):
    def __init__(self, model_path, config, label_count):
        super().__init__()
        parameters = config["hyperparameters"]
        backbone = AutoModel.from_pretrained(model_path, local_files_only=True, trust_remote_code=False,
                                             dtype=torch.bfloat16, attn_implementation="sdpa")
        backbone.config.use_cache = False
        lora = config["lora"]
        self.backbone = get_peft_model(backbone, LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION, r=lora["rank"], lora_alpha=lora["alpha"],
            lora_dropout=lora["dropout"], target_modules=lora["target_modules"], bias="none",
        ))
        if parameters["gradient_checkpointing"]:
            self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.dropout = nn.Dropout(parameters["classifier_dropout"])
        self.classifier = nn.Linear(backbone.config.hidden_size, label_count, dtype=torch.float32)

    def forward(self, input_ids, attention_mask):
        output = self.backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False,
                               return_dict=True)
        positions = torch.arange(input_ids.shape[1], device=input_ids.device).expand_as(input_ids)
        last = positions.masked_fill(attention_mask == 0, -1).amax(dim=1)
        hidden = output.last_hidden_state[torch.arange(len(input_ids), device=input_ids.device), last]
        return self.classifier(self.dropout(hidden.float()))

    def trainable_state(self):
        return {name: parameter.detach().cpu().clone() for name, parameter in self.named_parameters() if parameter.requires_grad}

    def load_trainable_state(self, state):
        expected = {name for name, parameter in self.named_parameters() if parameter.requires_grad}
        if set(state) != expected:
            raise ValueError("Adapter/classifier parameter names do not match checkpoint")
        parameters = dict(self.named_parameters())
        with torch.no_grad():
            for name, value in state.items():
                parameters[name].copy_(value)
