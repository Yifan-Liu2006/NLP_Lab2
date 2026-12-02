import copy
import gc
import json
import time

from train_pretrained import ROOT, QwenClassifier, read_json, seed_all, write_json

import torch
from torch import nn


def benchmark():
    config = read_json(ROOT / "configs" / "pretrained" / "qwen05_lora.json")
    resource = read_json(ROOT / config["resource_manifest"])
    torch.set_num_threads(4)
    seed_all(42)
    results = []
    for checkpointing, batch_size in ((False, 8), (False, 16), (True, 16)):
        trial = copy.deepcopy(config)
        trial["hyperparameters"]["gradient_checkpointing"] = checkpointing
        model = None
        try:
            model = QwenClassifier(ROOT / resource["local_path"], trial, 10).cuda().train()
            input_ids = torch.full((batch_size, 512), 1000, dtype=torch.long, device="cuda")
            mask = torch.ones_like(input_ids)
            labels = torch.arange(batch_size, device="cuda") % 10
            torch.cuda.reset_peak_memory_stats()
            times = []
            for step in range(4):
                model.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                started = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = nn.functional.cross_entropy(model(input_ids, mask).float(), labels)
                loss.backward()
                torch.cuda.synchronize()
                if step:
                    times.append(time.perf_counter() - started)
                del loss
            results.append({"gradient_checkpointing": checkpointing, "batch_size": batch_size,
                            "native_tokens": 512, "status": "passed",
                            "mean_forward_backward_seconds": sum(times) / len(times),
                            "samples_per_second": batch_size / (sum(times) / len(times)),
                            "peak_gpu_mib": torch.cuda.max_memory_allocated() / 1024 ** 2})
        except torch.OutOfMemoryError:
            results.append({"gradient_checkpointing": checkpointing, "batch_size": batch_size, "status": "out_of_memory"})
        finally:
            if model is not None:
                del model
            gc.collect()
            torch.cuda.empty_cache()
        print(json.dumps(results[-1]), flush=True)
    write_json(ROOT / "artifacts" / "pretrained" / "qwen_resource_benchmark.json", {
        "purpose": "synthetic resource-only benchmark; no validation-based parameter selection", "results": results
    })


if __name__ == "__main__":
    benchmark()
