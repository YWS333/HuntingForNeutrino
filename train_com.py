import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

import antgeom


INTERP_DIR = Path("interp_out_v2")
TRAIN_RUNS = [122, 123, 124, 125, 126, 127, 128]
VAL_RUNS = [129, 130]
TEST_RUNS = [147, 148, 149, 150, 151, 152, 153, 154]

BATCH_SIZE = 128
EPOCHS = 18
MAX_STEPS_PER_EPOCH = 1600
LR = 3e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 2
LOG_EVERY = 100
SEED = 42
REG_WEIGHT = 1.0
LR_PATIENCE = 2
EARLY_STOP_PATIENCE = 5
GRAD_CLIP_NORM = 1.0

MODEL_OUT = "level1_train_com.pt"
CKPT_PATH = MODEL_OUT
DO_TEST_ONLY = False

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PIN_MEMORY = torch.cuda.is_available()
AMP_ENABLED = torch.cuda.is_available()
GEOM = antgeom.AntGeom()
RUN_CACHE = {}
HDR_CACHE = {}


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = True
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def infer_dtype(path, shape):
    bpe = path.stat().st_size // int(np.prod(shape))
    dtype = {1: np.uint8, 2: np.int16, 4: np.float32, 8: np.float64}.get(bpe)
    if dtype is None:
        raise ValueError(f"Cannot infer dtype for {path.name}: bytes/elem={bpe}")
    return np.dtype(dtype)


def open_run(run):
    if run not in RUN_CACHE:
        meta = json.loads((INTERP_DIR / f"run{run}_meta.json").read_text())
        if str(meta.get("status", "")).lower() != "done":
            raise RuntimeError(f"run{run}: status != done")
        shape = tuple(int(meta[k]) for k in ("n_events", "n_ant", "nT"))
        files = meta["files"]
        hp = INTERP_DIR / files["H_mmap"]
        vp = INTERP_DIR / files["V_mmap"]
        RUN_CACHE[run] = {
            "shape": shape,
            "H": np.memmap(hp, dtype=infer_dtype(hp, shape), mode="r", shape=shape),
            "V": np.memmap(vp, dtype=infer_dtype(vp, shape), mode="r", shape=shape),
            "labels": np.load(INTERP_DIR / files["labels"]).astype(np.int64),
            "evnums": np.load(INTERP_DIR / files["eventNumbers"]).astype(np.int64),
        }
    return RUN_CACHE[run]


def open_header(run):
    if run not in HDR_CACHE:
        HDR_CACHE[run] = pd.read_csv(INTERP_DIR / f"run{run}_header.csv").sort_values("eventNumber").reset_index(drop=True)
    return HDR_CACHE[run]


def normalize_rows(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def normalize_waveforms(x):
    return ((x - x.mean(axis=(1, 2), keepdims=True)) / (x.std(axis=(1, 2), keepdims=True) + 1e-6)).astype(np.float32)


def angle_diff_torch(a, b):
    return torch.atan2(torch.sin(a - b), torch.cos(a - b))


def unit_to_theta_phi(vec):
    vec = F.normalize(vec, dim=1)
    theta = torch.acos(vec[:, 2].clamp(-1.0, 1.0))
    phi = torch.remainder(torch.atan2(vec[:, 1], vec[:, 0]), 2 * torch.pi)
    return theta, phi


def theta_phi_to_unit(theta, phi):
    s = np.sin(theta)
    return np.stack((s * np.cos(phi), s * np.sin(phi), np.cos(theta)), axis=1).astype(np.float32)


def get_body_basis(lat, lon, alt, heading_deg):
    x, y, z = GEOM.latlonaltToXYZ(lat, lon, alt)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    pos = np.stack((x, y, z), axis=1)

    x2, y2, z2 = GEOM.latlonaltToXYZ(lat, lon, alt + 100.0)
    up = normalize_rows(np.stack((x2 - x, y2 - y, z2 - z), axis=1))

    eps = 1e-4
    xe, ye, ze = GEOM.latlonaltToXYZ(lat, lon + eps, alt)
    east = np.stack((xe - x, ye - y, ze - z), axis=1)
    east = east - np.sum(east * up, axis=1, keepdims=True) * up
    east = normalize_rows(east)
    north = normalize_rows(np.cross(up, east))

    heading = np.deg2rad(np.asarray(heading_deg, dtype=np.float64))
    forward = normalize_rows(np.cos(heading)[:, None] * north + np.sin(heading)[:, None] * east)
    left = normalize_rows(np.cross(up, forward))
    return pos, forward, left, up


def antgeom_to_world_unit(theta, phi, heading_deg):
    phi0 = np.asarray(phi, dtype=np.float64) - np.deg2rad(np.asarray(heading_deg, dtype=np.float64))
    return theta_phi_to_unit(theta, phi0).astype(np.float64)


def world_to_antgeom_unit(world_vec, lat, lon, alt, heading_deg):
    x, y, z = GEOM.latlonaltToXYZ(lat, lon, alt)
    x2, y2, z2 = GEOM.latlonaltToXYZ(lat, lon, alt + 100.0)
    up = normalize_rows(np.stack((x2 - x, y2 - y, z2 - z), axis=1))
    rot = GEOM.get_rot_matrices(up, np.tile([0.0, 0.0, 1.0], (up.shape[0], 1)))
    world_vec = normalize_rows(np.asarray(world_vec, dtype=np.float64))
    vprime = np.einsum("ijk,ik->ij", rot, world_vec)
    r = np.linalg.norm(vprime, axis=1)
    rxy = np.sqrt(vprime[:, 0] ** 2 + vprime[:, 1] ** 2)
    theta = np.arccos(np.clip(vprime[:, 2] / np.maximum(r, 1e-12), -1.0, 1.0))
    phi0 = np.arctan2(vprime[:, 1], vprime[:, 0])
    phi = np.mod(phi0 + np.deg2rad(np.asarray(heading_deg, dtype=np.float64)), 2 * np.pi)
    return theta_phi_to_unit(theta, phi)


def body_to_antgeom_unit(vec_body, lat, lon, alt, heading_deg):
    _, forward, left, up = get_body_basis(lat, lon, alt, heading_deg)
    vec_body = normalize_rows(np.asarray(vec_body, dtype=np.float64))
    world_vec = (
        vec_body[:, [0]] * forward
        + vec_body[:, [1]] * left
        + vec_body[:, [2]] * up
    )
    return world_to_antgeom_unit(world_vec, lat, lon, alt, heading_deg)


def antgeom_to_body_unit(theta, phi, lat, lon, alt, heading_deg):
    _, forward, left, up = get_body_basis(lat, lon, alt, heading_deg)
    x, y, z = GEOM.latlonaltToXYZ(lat, lon, alt)
    x2, y2, z2 = GEOM.latlonaltToXYZ(lat, lon, alt + 100.0)
    up_world = normalize_rows(np.stack((x2 - x, y2 - y, z2 - z), axis=1))
    rot = GEOM.get_rot_matrices(up_world, np.tile([0.0, 0.0, 1.0], (up_world.shape[0], 1)))
    vprime = antgeom_to_world_unit(theta, phi, heading_deg)
    world_vec = np.einsum("ijk,ik->ij", np.transpose(rot, (0, 2, 1)), vprime)
    body_vec = np.stack(
        (
            np.sum(world_vec * forward, axis=1),
            np.sum(world_vec * left, axis=1),
            np.sum(world_vec * up, axis=1),
        ),
        axis=1,
    )
    return normalize_rows(body_vec).astype(np.float32)


def build_index(runs):
    rr, ii, yy, body_vecs, ant_vecs, metas = [], [], [], [], [], []
    for run in runs:
        run_data = open_run(run)
        hdr = open_header(run)
        if hdr.shape[0] != run_data["evnums"].shape[0]:
            raise RuntimeError(f"run{run}: header rows != memmap events")
        if not np.all(hdr["eventNumber"].to_numpy(np.int64) == run_data["evnums"]):
            raise RuntimeError(f"run{run}: eventNumber mismatch")

        lat = hdr["latitude"].to_numpy(float)
        lon = hdr["longitude"].to_numpy(float)
        alt = hdr["altitude"].to_numpy(float)
        heading = hdr["heading"].to_numpy(float)
        theta, phi = GEOM.getThetaPhiWaveWais(lat, lon, alt, heading)

        n = int(run_data["shape"][0])
        rr.append(np.full(n, run, dtype=np.int32))
        ii.append(np.arange(n, dtype=np.int32))
        yy.append(run_data["labels"].astype(np.int64))
        body_vecs.append(antgeom_to_body_unit(theta, phi, lat, lon, alt, heading))
        ant_vecs.append(theta_phi_to_unit(theta, phi))
        metas.append(np.stack((lat, lon, alt, heading), axis=1).astype(np.float32))

    return (
        np.concatenate(rr),
        np.concatenate(ii),
        np.concatenate(yy),
        np.concatenate(body_vecs),
        np.concatenate(ant_vecs),
        np.concatenate(metas),
    )


class JointDataset(Dataset):
    def __init__(self, rr, ii, y, body_vec, ant_vec, meta):
        self.runs = rr.astype(np.int32)
        self.idxs = ii.astype(np.int32)
        self.y = y.astype(np.int64)
        self.body_vec = body_vec.astype(np.float32)
        self.ant_vec = ant_vec.astype(np.float32)
        self.meta = meta.astype(np.float32)
        self.nT = int(open_run(int(self.runs[0]))["shape"][2])

    def __len__(self):
        return int(self.y.size)

    def __getitem__(self, i):
        run = int(self.runs[i])
        idx = int(self.idxs[i])
        run_data = open_run(run)
        x = np.stack(
            (
                np.asarray(run_data["H"][idx], dtype=np.float32),
                np.asarray(run_data["V"][idx], dtype=np.float32),
            ),
            axis=0,
        )
        return (
            torch.from_numpy(normalize_waveforms(x)),
            torch.tensor(self.y[i], dtype=torch.long),
            torch.from_numpy(self.body_vec[i]),
            torch.from_numpy(self.ant_vec[i]),
            torch.from_numpy(self.meta[i]),
            torch.tensor(run, dtype=torch.int32),
        )


class ResidualBlock(nn.Module):
    def __init__(self, cin, cout, stride=(1, 1)):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.skip = (
            nn.Identity()
            if stride == (1, 1) and cin == cout
            else nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout))
        )

    def forward(self, x):
        y = F.gelu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.gelu(y + self.skip(x))


class TrainCom(nn.Module):
    def __init__(self, nT):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=(3, 7), padding=(1, 3), bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            ResidualBlock(32, 64, stride=(2, 2)),
            ResidualBlock(64, 128, stride=(2, 2)),
            ResidualBlock(128, 128, stride=(2, 2)),
            nn.AdaptiveAvgPool2d((1, 8)),
        )
        self.shared = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8, 256),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(256, 128),
            nn.GELU(),
        )
        self.cls_head = nn.Linear(128, 3)
        self.vec_head = nn.Linear(128, 3)

    def forward(self, x):
        z = self.shared(self.features(x))
        return self.cls_head(z), F.normalize(self.vec_head(z), dim=1)


def joint_loss(logits, vec_pred, y_true, body_vec_true, class_weight):
    cls_loss = F.cross_entropy(logits, y_true, weight=class_weight)
    signal_mask = y_true != 0
    if signal_mask.any():
        dot = (vec_pred[signal_mask] * F.normalize(body_vec_true[signal_mask], dim=1)).sum(dim=1).clamp(-1.0, 1.0)
        reg_loss = (1.0 - dot).mean()
    else:
        reg_loss = cls_loss.new_zeros(())
    return cls_loss + REG_WEIGHT * reg_loss, cls_loss.detach(), reg_loss.detach()


def evaluate(model, loader):
    model.eval()
    cm = torch.zeros((3, 3), dtype=torch.long)
    ang_all, theta_err, phi_err = [], [], []

    with torch.no_grad():
        for x, y_true, _, ant_vec_true, meta, _ in loader:
            x = x.to(DEVICE, non_blocking=PIN_MEMORY)
            y_true = y_true.to(DEVICE, non_blocking=PIN_MEMORY)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=AMP_ENABLED):
                logits, body_vec_pred = model(x)
            y_pred = logits.argmax(dim=1)

            for t, p in zip(y_true.view(-1), y_pred.view(-1)):
                cm[int(t), int(p)] += 1

            keep = ((y_true != 0) & (y_pred != 0)).cpu().numpy()
            if not keep.any():
                continue

            meta_np = meta.numpy()[keep]
            ant_pred_np = body_to_antgeom_unit(
                body_vec_pred[keep].float().cpu().numpy(),
                meta_np[:, 0],
                meta_np[:, 1],
                meta_np[:, 2],
                meta_np[:, 3],
            )
            ant_pred = torch.from_numpy(ant_pred_np)
            ant_true = ant_vec_true[keep]
            cos = (ant_pred * ant_true).sum(dim=1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
            ang_all.append(torch.acos(cos))
            theta_true, phi_true = unit_to_theta_phi(ant_true)
            theta_pred, phi_pred = unit_to_theta_phi(ant_pred)
            theta_err.append((theta_pred - theta_true).abs())
            phi_err.append(angle_diff_torch(phi_pred, phi_true).abs())

    cm = cm.numpy()
    rec = np.diag(cm).astype(np.float64) / np.maximum(cm.sum(axis=1), 1)
    out = {
        "y0_recall": float(rec[0]),
        "y1_recall": float(rec[1]),
        "y2_recall": float(rec[2]),
        "background_fpr": float((cm[0, 1] + cm[0, 2]) / max(cm[0].sum(), 1)),
        "signal_recall": float((cm[1, 1] + cm[1, 2] + cm[2, 1] + cm[2, 2]) / max(cm[1].sum() + cm[2].sum(), 1)),
    }
    if ang_all:
        ang = torch.cat(ang_all).numpy()
        theta = torch.cat(theta_err).numpy()
        phi = torch.cat(phi_err).numpy()
        out.update(
            {
                "mae_vec_ang_deg": float(np.rad2deg(ang).mean()),
                "mae_theta_deg": float(np.rad2deg(theta).mean()),
                "mae_phi_deg": float(np.rad2deg(phi).mean()),
            }
        )
    else:
        out.update({"mae_vec_ang_deg": None, "mae_theta_deg": None, "mae_phi_deg": None})
    return out


def format_metrics(m):
    keys = (
        "y0_recall",
        "y1_recall",
        "y2_recall",
        "background_fpr",
        "signal_recall",
        "mae_vec_ang_deg",
        "mae_theta_deg",
        "mae_phi_deg",
    )
    return {k: (None if m[k] is None else round(m[k], 4)) for k in keys}


def make_loader(ds, shuffle=False, sampler=None, drop_last=False):
    return DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        drop_last=drop_last,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        persistent_workers=NUM_WORKERS > 0,
    )


def save_ckpt(model, train_ds, epoch, metrics, best_score):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "nT": train_ds.nT,
            "epoch": epoch,
            "metrics": metrics,
            "best_score": best_score,
            "train_runs": TRAIN_RUNS,
            "val_runs": VAL_RUNS,
            "test_runs": TEST_RUNS,
            "max_steps_per_epoch": MAX_STEPS_PER_EPOCH,
        },
        MODEL_OUT,
    )


def load_ckpt(model, path):
    ckpt = torch.load(path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    return ckpt


def val_score(m):
    angle_term = 0.0 if m["mae_vec_ang_deg"] is None else m["mae_vec_ang_deg"] / 20.0
    return m["signal_recall"] - m["background_fpr"] - angle_term


def test_only():
    val_ds = JointDataset(*build_index(VAL_RUNS))
    model = TrainCom(val_ds.nT).to(DEVICE)
    ckpt = load_ckpt(model, CKPT_PATH)
    print(
        "[CKPT]",
        {
            "epoch": ckpt.get("epoch"),
            "best_score": ckpt.get("best_score"),
            "train_runs": ckpt.get("train_runs"),
            "val_runs": ckpt.get("val_runs"),
            "test_runs": ckpt.get("test_runs"),
            "max_steps_per_epoch": ckpt.get("max_steps_per_epoch"),
        },
    )
    print("[RELOAD val]", format_metrics(evaluate(model, make_loader(val_ds))))

    all_ds = JointDataset(*build_index(TEST_RUNS))
    for run in TEST_RUNS:
        run_ds = JointDataset(*build_index([run]))
        run_loader = DataLoader(run_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        print(f"[TEST run{run}] {format_metrics(evaluate(model, run_loader))}")
    print(f"[TEST all runs] {format_metrics(evaluate(model, make_loader(all_ds)))}")


def main():
    set_seed()
    train_ds = JointDataset(*build_index(TRAIN_RUNS))
    val_ds = JointDataset(*build_index(VAL_RUNS))

    cls_counts = np.bincount(train_ds.y, minlength=3).astype(np.float64)
    cls_weights = 1.0 / np.maximum(cls_counts, 1.0)
    sampler = WeightedRandomSampler(torch.from_numpy(cls_weights[train_ds.y]).double(), len(train_ds), replacement=True)
    w = cls_counts.sum() / np.maximum(cls_counts, 1.0)
    class_weight = torch.tensor(w / w.mean(), dtype=torch.float32, device=DEVICE)

    tr_loader = make_loader(train_ds, sampler=sampler, drop_last=True)
    va_loader = make_loader(val_ds)

    model = TrainCom(train_ds.nT).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=LR_PATIENCE)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP_ENABLED)
    best, bad = -1e9, 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        sums = {"loss": 0.0, "cls": 0.0, "reg": 0.0}
        steps = 0
        for step, (x, y_true, body_vec_true, _, _, _) in enumerate(tr_loader, start=1):
            x = x.to(DEVICE, non_blocking=PIN_MEMORY)
            y_true = y_true.to(DEVICE, non_blocking=PIN_MEMORY)
            body_vec_true = body_vec_true.to(DEVICE, non_blocking=PIN_MEMORY)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=AMP_ENABLED):
                logits, vec_pred = model(x)
                loss, cls_loss, reg_loss = joint_loss(logits, vec_pred, y_true, body_vec_true, class_weight)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            scaler.step(opt)
            scaler.update()

            sums["loss"] += loss.item()
            sums["cls"] += cls_loss.item()
            sums["reg"] += reg_loss.item()
            steps = step
            if step % LOG_EVERY == 0:
                print(
                    f"epoch {epoch:02d} step {step:05d} "
                    f"loss {sums['loss']/LOG_EVERY:.4f} "
                    f"(cls {sums['cls']/LOG_EVERY:.4f} reg {sums['reg']/LOG_EVERY:.4f})"
                )
                sums = dict.fromkeys(sums, 0.0)
            if step >= MAX_STEPS_PER_EPOCH:
                break

        metrics = evaluate(model, va_loader)
        score = val_score(metrics)
        sched.step(score)
        print(f"epoch {epoch:02d} steps {steps:04d} lr {opt.param_groups[0]['lr']:.2e} VAL: {format_metrics(metrics)}")
        if score > best:
            best, bad = score, 0
            save_ckpt(model, train_ds, epoch, metrics, best)
            print(f"saved best -> {MODEL_OUT}")
        else:
            bad += 1
            if bad >= EARLY_STOP_PATIENCE:
                print(f"early stop at epoch {epoch:02d}")
                break

    print("done. best val score =", round(best, 4))


if __name__ == "__main__":
    test_only() if DO_TEST_ONLY else main()
