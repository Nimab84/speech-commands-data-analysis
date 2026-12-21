"""A small convolutional classifier on time-by-mel spectrograms."""

import copy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score


class LogMelCNN(nn.Module):
    def __init__(self, config, classes):
        super().__init__()
        first, second, third = config["channels"]
        height, width = config["pooled_shape"]
        hidden = config["hidden_units"]
        self.encoder = nn.Sequential(
            nn.Conv2d(1, first, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(first), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(first, second, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(second), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(second, third, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(third), nn.ReLU(), nn.AdaptiveAvgPool2d((height, width)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(third * height * width, hidden),
            nn.ReLU(), nn.Dropout(config["dropout"]), nn.Linear(hidden, classes),
        )

    def forward(self, inputs):
        return self.classifier(self.encoder(inputs))


def normalize(matrix, mean, scale):
    return torch.from_numpy(((matrix - mean) / scale).astype(np.float32))[:, None, :, :]


def infer(model, tensor, batch_size):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(x) for x in tensor.split(batch_size)]).argmax(dim=1).numpy()


def fit_cnn(train, train_y, valid, valid_y, config):
    cfg = config["cnn"]
    torch.set_num_threads(cfg["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    n_labels = len(config["labels"])
    mean = train.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    scale = np.maximum(train.std(axis=(0, 1), dtype=np.float64), 1e-6).astype(np.float32)
    train_t = normalize(train, mean, scale)
    valid_t = normalize(valid, mean, scale)
    target_t = torch.from_numpy(train_y)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    selected = None
    for lr in sorted(cfg["learning_rates"]):
        torch.manual_seed(cfg["seed"])
        loader = DataLoader(
            TensorDataset(train_t, target_t), batch_size=cfg["batch_size"], shuffle=True,
            generator=torch.Generator().manual_seed(cfg["seed"]),
        )
        model = LogMelCNN(cfg, n_labels)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg["weight_decay"])
        best_score = -1.0
        last_improvement = 0
        for epoch in range(1, cfg["max_epochs"] + 1):
            model.train()
            total_loss = 0.0
            for x, y in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(x), y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(y)
            predicted = infer(model, valid_t, cfg["batch_size"])
            score = f1_score(valid_y, predicted, labels=range(n_labels), average="macro", zero_division=0)
            history.append({
                "learning_rate": lr, "seed": cfg["seed"], "epoch": epoch,
                "train_loss": total_loss / len(train_y), "validation_macro_f1": score,
            })
            print(f"CNN lr={lr:g}, epoch {epoch}: validation Macro-F1 {score:.4f}", flush=True)
            if score > best_score:
                best_score = score
                last_improvement = epoch
                if selected is None or score > selected["validation_macro_f1"]:
                    selected = {
                        "learning_rate": lr, "epoch": epoch, "validation_macro_f1": score,
                        "state_dict": copy.deepcopy(model.state_dict()),
                        "mean": torch.from_numpy(mean), "scale": torch.from_numpy(scale),
                        "parameters": sum(p.numel() for p in model.parameters()),
                    }
            if epoch - last_improvement >= cfg["patience"]:
                break
    return selected, history
