from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


# -------:contentReference[oaicite:0]{index=0}--------------------
# Reproducibility
# ---------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------
class DrivingMLP(nn.Module):
    def __init__(self, input_dim: int = 259) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Tanh(),  # steering hould stay in [-1, 1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------
class DrivingDataset(Dataset):
    def __init__(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        sample_weights: np.ndarray,
        obs_mean: np.ndarray,
        obs_std: np.ndarray,
    ) -> None:
        self.observations = observations.astype(np.float32)
        self.actions = actions.astype(np.float32)
        self.sample_weights = sample_weights.astype(np.float32)

        self.obs_mean = obs_mean.astype(np.float32)
        self.obs_std = obs_std.astype(np.float32)

    def __len__(self) -> int:
        return len(self.observations)

    def __getitem__(self, idx: int):
        x = (self.observations[idx] - self.obs_mean) / self.obs_std
        y = self.actions[idx]
        w = self.sample_weights[idx]
        return (
            torch.from_numpy(x),
            torch.from_numpy(y),
            torch.tensor(w, dtype=torch.float32),
        )


# ---------------------------------------------------------------------
# Loading and validation
# ---------------------------------------------------------------------
def load_jsonl_files(
    dataset_dir: Path,
    human_weight: float,
    controller_weight: float,
) -> List[dict]:
    records: List[dict] = []
    files = sorted(dataset_dir.glob("*.jsonl"))

    if not files:
        raise FileNotFoundError(f"No .jsonl files found in: {dataset_dir}")

    for path in files:
        with path.open("r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue

                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    print(f"[SKIP] Invalid JSON: {path.name}:{line_num}")
                    continue

                obs = row.get("observation")
                steer = row.get("action_steering")
                throttle = row.get("action_throttle")
                source = row.get("source", "unknown")

                if not isinstance(obs, list):
                    continue
                if len(obs) != 259:
                    continue
                if steer is None or throttle is None:
                    continue
                if source not in {
                    "human",
                    "controller",
                    "dagger_controller",
                    "human_correction",
                }:
                    continue

                try:
                    obs_arr = np.asarray(obs, dtype=np.float32)
                    action_arr = np.asarray([steer], dtype=np.float32)
                except (TypeError, ValueError):
                    continue

                if not np.all(np.isfinite(obs_arr)):
                    continue
                if not np.all(np.isfinite(action_arr)):
                    continue

                if source == "human":
                    weight = 1.5
                elif source == "human_correction":
                    weight = 3.0
                elif source == "dagger_controller":
                    weight = 1.25
                else:
                    weight = 0.1
                records.append(
                    {
                        "file": path.name,
                        "episode_id": row.get("episode_id", 0),
                        "source": source,
                        "observation": obs_arr,
                        "action": action_arr,
                        "weight": float(weight),
                    }
                )

    if not records:
        raise RuntimeError("No valid training records found.")

    return records


def split_by_episode(
    records: List[dict],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Tuple[List[dict], List[dict], List[dict]]:
    episode_groups: Dict[str, List[dict]] = defaultdict(list)

    for row in records:
        # file name is included because episode_id restarts in each run
        key = f"{row['file']}::episode_{row['episode_id']}"
        episode_groups[key].append(row)

    episode_keys = list(episode_groups.keys())
    random.Random(seed).shuffle(episode_keys)

    if len(episode_keys) < 3:
        print("[WARN] Fewer than 3 episodes found; falling back to sample-level split.")
        shuffled = records[:]
        random.Random(seed).shuffle(shuffled)

        n = len(shuffled)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        train_rows = shuffled[:n_train]
        val_rows = shuffled[n_train:n_train + n_val]
        test_rows = shuffled[n_train + n_val:]
        return train_rows, val_rows, test_rows

    n_total = len(episode_keys)
    n_train = max(1, int(n_total * train_ratio))
    n_val = max(1, int(n_total * val_ratio))

    train_keys = set(episode_keys[:n_train])
    val_keys = set(episode_keys[n_train:n_train + n_val])
    test_keys = set(episode_keys[n_train + n_val:])

    train_rows: List[dict] = []
    val_rows: List[dict] = []
    test_rows: List[dict] = []

    for key, rows in episode_groups.items():
        if key in train_keys:
            train_rows.extend(rows)
        elif key in val_keys:
            val_rows.extend(rows)
        else:
            test_rows.extend(rows)

    return train_rows, val_rows, test_rows


def rows_to_arrays(rows: List[dict]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    observations = np.stack([r["observation"] for r in rows])
    actions = np.stack([r["action"] for r in rows])
    weights = np.asarray([r["weight"] for r in rows], dtype=np.float32)
    return observations, actions, weights


# ---------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------
def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float]:
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_steer_abs = 0.0
    total_count = 0

    for x, y, w in loader:
        x = x.to(device)
        y = y.to(device)
        w = w.to(device)

        with torch.set_grad_enabled(training):
            pred = model(x)

            # Huber per output dimension, then average steering/throttle loss
            loss_per_dim = criterion(pred, y)
            loss_per_sample = loss_per_dim.mean(dim=1)

            # Weight human/controller samples differently if desired
            loss = (loss_per_sample * w).sum() / w.sum()

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        abs_err = torch.abs(pred - y)

        batch_size = x.size(0)
        total_loss += loss.item() * batch_size
        total_steer_abs += abs_err[:, 0].sum().item()
        total_count += batch_size

    mean_loss = total_loss / max(total_count, 1)
    steer_mae = total_steer_abs / max(total_count, 1)

    return mean_loss, steer_mae


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=str, default="datasets")
    parser.add_argument("--output", type=str, default="models/bc_mlp_best.pt")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--human-weight", type=float, default=1.5)
    parser.add_argument("--controller-weight", type=float, default=1.0)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=12)
    args = parser.parse_args()

    set_seed(args.seed)

    dataset_dir = Path(args.dataset_dir)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("[LOAD] Reading dataset...")
    records = load_jsonl_files(
        dataset_dir=dataset_dir,
        human_weight=args.human_weight,
        controller_weight=args.controller_weight,
    )

    human_count = sum(r["source"] == "human" for r in records)
    controller_count = sum(r["source"] == "controller" for r in records)

    print(f"[LOAD] Total samples:      {len(records)}")
    print(f"[LOAD] Human samples:      {human_count}")
    print(f"[LOAD] Controller samples: {controller_count}")

    train_rows, val_rows, test_rows = split_by_episode(
        records=records,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    if not train_rows or not val_rows or not test_rows:
        raise RuntimeError(
            "Train/val/test split produced an empty set. "
            "Collect more episodes before training."
        )

    x_train, y_train, w_train = rows_to_arrays(train_rows)
    x_val, y_val, w_val = rows_to_arrays(val_rows)
    x_test, y_test, w_test = rows_to_arrays(test_rows)

    obs_mean = x_train.mean(axis=0)
    obs_std = x_train.std(axis=0)
    obs_std[obs_std < 1e-6] = 1.0

    print(f"[SPLIT] Train: {len(train_rows)}")
    print(f"[SPLIT] Val:   {len(val_rows)}")
    print(f"[SPLIT] Test:  {len(test_rows)}")

    train_ds = DrivingDataset(x_train, y_train, w_train, obs_mean, obs_std)
    val_ds = DrivingDataset(x_val, y_val, w_val, obs_mean, obs_std)
    test_ds = DrivingDataset(x_test, y_test, w_test, obs_mean, obs_std)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] {device}")

    model = DrivingMLP(input_dim=259).to(device)

    # Huber loss is less sensitive to occasional outlier actions than plain MSE.
    criterion = nn.HuberLoss(delta=1.0, reduction="none")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    best_val_loss = float("inf")
    patience_left = args.patience

    for epoch in range(1, args.epochs + 1):
        train_loss, train_steer_mae = run_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
        )

        val_loss, val_steer_mae = run_epoch(
            model=model,
            loader=val_loader,
            optimizer=None,
            criterion=criterion,
            device=device,
        )

        print(
            f"[EPOCH {epoch:03d}] "
            f"train_loss={train_loss:.6f} "
            f"val_loss={val_loss:.6f} "
            f"val_steer_mae={val_steer_mae:.4f} "
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_left = args.patience

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "obs_mean": obs_mean,
                    "obs_std": obs_std,
                    "input_dim": 259,
                    "human_weight": args.human_weight,
                    "controller_weight": args.controller_weight,
                },
                output_path,
            )
            print(f"  [SAVE] Best checkpoint -> {output_path}")
        else:
            patience_left -= 1
            if patience_left <= 0:
                print("[EARLY STOP] Validation did not improve.")
                break

    print("[TEST] Loading best checkpoint...")
    checkpoint = torch.load(output_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_loss, test_steer_mae = run_epoch(
        model=model,
        loader=test_loader,
        optimizer=None,
        criterion=criterion,
        device=device,
    )

    print(
        f"[TEST] loss={test_loss:.6f} "
        f"steer_mae={test_steer_mae:.4f} "
    )


if __name__ == "__main__":
    main()