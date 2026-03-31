import json
from pathlib import Path
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

# -----------------------------
# Configuration
# -----------------------------
INTERP_DIR = Path("interp_out_v2")
TRAIN_RUNS = [122, 123, 124, 125, 126, 127, 128, 129]
VAL_RUNS   = [130]

BATCH_SIZE = 128
EPOCHS = 8
LR = 3e-4
NUM_WORKERS = 2
PIN_MEMORY = False
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_OUT = "level1_cnn_3class_v1.pt"


TEST_RUNS = [147, 148, 149, 150, 151, 152, 153, 154]
CKPT_PATH = MODEL_OUT
DO_TEST_ONLY = True

LOG_EVERY = 200          # Logging interval in training steps
# -----------------------------


def infer_dtype(path: Path, shape):
    n = int(np.prod(shape))
    bpe = path.stat().st_size // n
    dt = {1: np.uint8, 2: np.int16, 4: np.float32, 8: np.float64}.get(bpe)
    if dt is None:
        raise ValueError(f"Cannot infer dtype for {path.name}: bytes/elem={bpe}")
    return np.dtype(dt)


RUN_CACHE = {}  # run -> dict(meta, H, V, labels, evnums, shape)


def open_run(run: int):
    if run in RUN_CACHE:
        return RUN_CACHE[run]

    meta = json.loads((INTERP_DIR / f"run{run}_meta.json").read_text())
    if str(meta.get("status", "")).lower() != "done":
        raise RuntimeError(f"run{run}: status != done")

    nE, nA, nT = int(meta["n_events"]), int(meta["n_ant"]), int(meta["nT"])
    shape = (nE, nA, nT)
    f = meta["files"]

    Hp = INTERP_DIR / f["H_mmap"]
    Vp = INTERP_DIR / f["V_mmap"]
    dtH = infer_dtype(Hp, shape)
    dtV = infer_dtype(Vp, shape)

    H = np.memmap(Hp, dtype=dtH, mode="r", shape=shape)
    V = np.memmap(Vp, dtype=dtV, mode="r", shape=shape)

    labels = np.load(INTERP_DIR / f["labels"]).astype(np.int64)  # 0/1/2
    evnums = np.load(INTERP_DIR / f["eventNumbers"]).astype(np.int64)

    RUN_CACHE[run] = dict(meta=meta, H=H, V=V, labels=labels, evnums=evnums, shape=shape)
    return RUN_CACHE[run]


def build_index(runs):
    """Return run indices, event indices, and labels without loading matrix contents."""
    rr, ii, yy = [], [], []
    for r in runs:
        R = open_run(r)
        y = R["labels"]
        nE = int(R["shape"][0])
        rr.append(np.full(nE, r, dtype=np.int32))
        ii.append(np.arange(nE, dtype=np.int32))
        yy.append(y.astype(np.int64))
    rr = np.concatenate(rr)
    ii = np.concatenate(ii)
    yy = np.concatenate(yy)
    return rr, ii, yy


def print_class_stats(name, y):
    y = np.asarray(y)
    print(f"{name}: N={y.size}")
    for k in [0, 1, 2]:
        print(f"  y={k}: {int((y==k).sum())}")
    print(f"  signal frac (y!=0): {float((y!=0).mean()):.6g}")


class InterpDataset(Dataset):
    """
    Each sample returns:
      x: float32 tensor of shape (C=2, H=48, W=nT)
      y: int64 scalar in {0,1,2}
    """
    def __init__(self, runs_arr, idx_arr, y_arr):
        self.runs = runs_arr.astype(np.int32)
        self.idxs = idx_arr.astype(np.int32)
        self.y = y_arr.astype(np.int64)

        # nT is globally consistent across runs
        r0 = int(self.runs[0])
        self.nT = int(open_run(r0)["shape"][2])

    def __len__(self):
        return int(self.y.size)

    def __getitem__(self, k):
        r = int(self.runs[k])
        i = int(self.idxs[k])
        y = int(self.y[k])

        R = open_run(r)
        H = R["H"]; V = R["V"]

        xH = np.asarray(H[i], dtype=np.float32)  # (48,nT)
        xV = np.asarray(V[i], dtype=np.float32)

        x = np.stack([xH, xV], axis=0)           # (2,48,nT), channel-first for PyTorch

        # Per-event normalization reduces dependence on absolute amplitude scale
        norm = np.sqrt((x*x).mean())+1e-6
        x = x/norm

        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


class SmallCNN(nn.Module):
    """Input (B,2,48,nT) -> logits (B,3)."""
    def __init__(self, nT):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),   # (48,nT) -> (24,nT/2)

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),   # -> (12,nT/4)

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((1, 1)),  # -> (64,1,1)
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 3),
        )

    def forward(self, x):
        x = self.net(x)
        return self.head(x)

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total = 0
    correct = 0

    # 3x3 confusion matrix
    cm = torch.zeros((3, 3), dtype=torch.long)

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        pred = torch.argmax(logits, dim=1)

        total += y.numel()
        correct += (pred == y).sum().item()

        for t, p in zip(y.view(-1), pred.view(-1)):
            cm[int(t), int(p)] += 1

    acc = correct / max(total, 1)
    return acc, cm.cpu().numpy()

import torch.nn.functional as F

@torch.no_grad()
def eval_one_run(model, run, batch_size=128, device="cpu"):
    runs_arr, idx_arr, y_arr = build_index([run])
    ds = InterpDataset(runs_arr, idx_arr, y_arr)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=0, pin_memory=False)

    model.eval()
    cm = torch.zeros((3,3), dtype=torch.long)
    probs0 = []
    ys = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        p = F.softmax(logits, dim=1)        # (B,3)
        pred = torch.argmax(p, dim=1)

        for t, pr in zip(y.view(-1), pred.view(-1)):
            cm[int(t), int(pr)] += 1

        probs0.append(p[:,0].detach().cpu()) # p(background)
        ys.append(y.detach().cpu())

    probs0 = torch.cat(probs0).numpy()
    ys = torch.cat(ys).numpy()
    cm_np = cm.cpu().numpy()

    # Metrics: per-class recall, background FPR, and signal recall
    tp = np.diag(cm_np).astype(np.float64)
    rec = tp / np.maximum(cm_np.sum(axis=1), 1)

    n0 = cm_np[0].sum()
    fp0 = cm_np[0,1] + cm_np[0,2]
    fpr0 = fp0 / max(n0, 1)

    signal_recall = (cm_np[1,1] + cm_np[2,2]) / max(cm_np[1].sum() + cm_np[2].sum(), 1)

    return cm_np, rec, fpr0, signal_recall, probs0, ys


def threshold_scan(probs0, ys, targets_fpr=(1e-2, 1e-3, 1e-4, 1e-5)):
    """
    probs0: p(background)
    ys: true labels in {0,1,2}
    Perform a binary threshold scan using p_signal = 1 - p0.
    """
    p_sig = 1.0 - probs0
    y_sig = (ys != 0).astype(np.int64)

    # Use only background events to define the false-positive rate
    p0_bg = p_sig[y_sig == 0]
    p0_sig = p_sig[y_sig == 1]

    if p0_bg.size == 0 or p0_sig.size == 0:
        return []

    results = []
    # For each target FPR, choose a threshold such that the fraction
    # of background events above threshold is approximately the target FPR.
    # Threshold = (1 - FPR) quantile of the background score distribution.
    for fpr in targets_fpr:
        q = 1.0 - float(fpr)
        q = min(max(q, 0.0), 1.0)
        thr = float(np.quantile(p0_bg, q))

        fp = (p0_bg >= thr).mean()
        tpr = (p0_sig >= thr).mean()  # Signal recall at this threshold
        results.append((fpr, thr, fp, tpr))

    return results


def test_only():
    r0 = TEST_RUNS[0]
    R0 = open_run(r0)
    nT = int(R0["shape"][2])

    model = SmallCNN(nT=nT).to(DEVICE)
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print("Loaded checkpoint:", CKPT_PATH, "nT:", nT)

    all_probs0 = []
    all_ys = []

    for r in TEST_RUNS:
        cm, rec, fpr0, sig_rec, probs0, ys = eval_one_run(model, r, batch_size=BATCH_SIZE, device=DEVICE)
        print(f"\n[TEST run{r}]")
        print("confusion matrix (rows=true, cols=pred):")
        print(cm)
        print(f"per-class recall: y0={rec[0]:.6f} y1={rec[1]:.6f} y2={rec[2]:.6f}")
        print(f"background FPR (0->1/2): {fpr0:.6g}")
        print(f"signal recall (y!=0): {sig_rec:.6g}")

        all_probs0.append(probs0)
        all_ys.append(ys)

    all_probs0 = np.concatenate(all_probs0)
    all_ys = np.concatenate(all_ys)

    print("\n[THRESHOLD SCAN on all TEST_RUNS] (p_signal = 1 - p0)")
    rows = threshold_scan(all_probs0, all_ys, targets_fpr=(1e-2, 1e-3, 1e-4, 1e-5))
    for target_fpr, thr, achieved_fpr, tpr in rows:
        print(f"targetFPR={target_fpr:g}  thr={thr:.6f}  achievedFPR={achieved_fpr:.6g}  signalRecall={tpr:.6g}")



def main():
    tr_runs, tr_idx, tr_y = build_index(TRAIN_RUNS)
    va_runs, va_idx, va_y = build_index(VAL_RUNS)

    print_class_stats("TRAIN", tr_y)
    print_class_stats("VAL", va_y)

    if (tr_y == 1).sum() == 0 or (tr_y == 2).sum() == 0:
        raise RuntimeError("Training set contains no y=1 or y=2 events. Expand TRAIN_RUNS or interpolate more runs first.")

    train_ds = InterpDataset(tr_runs, tr_idx, tr_y)
    val_ds   = InterpDataset(va_runs, va_idx, va_y)

    cls_counts = np.bincount(tr_y, minlength=3).astype(np.float64)
    cls_weights = 1.0 / np.maximum(cls_counts, 1.0)
    sample_weights = cls_weights[tr_y]
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights).double(),
        num_samples=len(train_ds),
        replacement=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        shuffle = False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        drop_last=True,
        persistent_workers = (NUM_WORKERS > 0),
        prefetch_factor = 2,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        persistent_workers = (NUM_WORKERS > 0),
        prefetch_factor = 2,
    )

    nT = train_ds.nT
    model = SmallCNN(nT=nT).to(DEVICE)

    w = cls_counts.sum() / np.maximum(cls_counts, 1.0)
    w = w / w.mean()
    w[1] *= 1.5
    class_weight = torch.tensor(w, dtype=torch.float32, device=DEVICE)

    crit = nn.CrossEntropyLoss(weight=class_weight)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    print("device:", DEVICE, "nT:", nT)
    print("class counts:", cls_counts, "class_weight:", w)

    best_acc = -1.0
    patience = 1
    bad = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running = 0.0

        for step, (x, y) in enumerate(train_loader, 1):
            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()

            running += loss.item()

            if step % LOG_EVERY == 0:
                print(f"epoch {epoch:02d} step {step:05d} loss {running/LOG_EVERY:.4f}")
                running = 0.0

            if step >= 3500:
                break

        val_acc, cm = evaluate(model, val_loader, DEVICE)
        print(f"epoch {epoch:02d} VAL acc={val_acc:.4f}")
        print("confusion matrix (rows=true, cols=pred):")
        print(cm)

        if val_acc > best_acc:
            best_acc = val_acc
            bad = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "nT": nT,
                    "train_runs": TRAIN_RUNS,
                    "val_runs": VAL_RUNS,
                    "class_counts": cls_counts,
                },
                MODEL_OUT,
            )
            print("saved best ->", MODEL_OUT)
        else:
            bad += 1
            if bad >= patience:
                print("Early stop.")
                break

    print("done. best val acc =", best_acc)


if __name__ == "__main__":
    if DO_TEST_ONLY:
        test_only()
    else:
        main()
