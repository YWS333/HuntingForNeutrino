import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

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
GRAD_CLIP_NORM = 1.0
LR_PATIENCE = 2
EARLY_STOP_PATIENCE = 5

MODEL_OUT = "level1_train_angle.pt"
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
    theta = np.arccos(np.clip(vprime[:, 2] / np.maximum(r, 1e-12), -1.0, 1.0))
    phi = np.mod(np.arctan2(vprime[:, 1], vprime[:, 0]) + np.deg2rad(np.asarray(heading_deg, dtype=np.float64)), 2 * np.pi)
    return theta_phi_to_unit(theta, phi)


def body_to_antgeom_unit(vec_body, lat, lon, alt, heading_deg):
    _, forward, left, up = get_body_basis(lat, lon, alt, heading_deg)
    vec_body = normalize_rows(np.asarray(vec_body, dtype=np.float64))
    world_vec = vec_body[:, [0]] * forward + vec_body[:, [1]] * left + vec_body[:, [2]] * up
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
    rr, ii, body_vecs, ant_vecs, metas = [], [], [], [], []
    for run in runs:
        run_data = open_run(run)
        hdr = open_header(run)
        if hdr.shape[0] != run_data["evnums"].shape[0]:
            raise RuntimeError(f"run{run}: header rows != memmap events")
        if not np.all(hdr["eventNumber"].to_numpy(np.int64) == run_data["evnums"]):
            raise RuntimeError(f"run{run}: eventNumber mismatch")

        mask = hdr["isWAIS"].astype(bool).to_numpy() | hdr["isWAISH"].astype(bool).to_numpy()
        if not mask.any():
            continue

        lat = hdr["latitude"].to_numpy(float)
        lon = hdr["longitude"].to_numpy(float)
        alt = hdr["altitude"].to_numpy(float)
        heading = hdr["heading"].to_numpy(float)
        theta, phi = GEOM.getThetaPhiWaveWais(lat, lon, alt, heading)
        idx = np.where(mask)[0].astype(np.int32)

        rr.append(np.full(idx.size, run, dtype=np.int32))
        ii.append(idx)
        body_vecs.append(antgeom_to_body_unit(theta, phi, lat, lon, alt, heading)[idx])
        ant_vecs.append(theta_phi_to_unit(theta, phi)[idx])
        metas.append(np.stack((lat, lon, alt, heading), axis=1).astype(np.float32)[idx])

    concat = lambda xs, axis=0, shape=None, dtype=np.float32: np.concatenate(xs, axis=axis) if xs else np.zeros(shape, dtype)
    return (
        concat(rr, shape=(0,), dtype=np.int32),
        concat(ii, shape=(0,), dtype=np.int32),
        concat(body_vecs, axis=0, shape=(0, 3)),
        concat(ant_vecs, axis=0, shape=(0, 3)),
        concat(metas, axis=0, shape=(0, 4)),
    )


class AngleDataset(Dataset):
    def __init__(self, rr, ii, body_vec, ant_vec, meta):
        if rr.size == 0:
            raise RuntimeError("Empty dataset.")
        self.runs = rr.astype(np.int32)
        self.idxs = ii.astype(np.int32)
        self.body_vec = body_vec.astype(np.float32)
        self.ant_vec = ant_vec.astype(np.float32)
        self.meta = meta.astype(np.float32)
        self.nT = int(open_run(int(self.runs[0]))["shape"][2])

    def __len__(self):
        return int(self.body_vec.shape[0])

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
            torch.tensor(run, dtype=torch.int32),
            torch.from_numpy(self.body_vec[i]),
            torch.from_numpy(self.ant_vec[i]),
            torch.from_numpy(self.meta[i]),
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


class TrainAngle(nn.Module):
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
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8, 256),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(64, 3),
        )

    def forward(self, x):
        return F.normalize(self.head(self.features(x)), dim=1)


def unit_vector_loss(pred, target):
    dot = (F.normalize(pred, dim=1) * F.normalize(target, dim=1)).sum(dim=1).clamp(-1.0, 1.0)
    loss = (1.0 - dot).mean()
    return loss, {"loss": loss.detach(), "mean_dot": dot.mean().detach()}


def evaluate(model, loader):
    model.eval()
    ang_all, theta_err, phi_err = [], [], []
    with torch.no_grad():
        for x, _, _, ant_vec_true, meta in loader:
            x = x.to(DEVICE, non_blocking=PIN_MEMORY)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=AMP_ENABLED):
                body_vec_pred = model(x)

            meta_np = meta.numpy()
            ant_pred_np = body_to_antgeom_unit(
                body_vec_pred.float().cpu().numpy(),
                meta_np[:, 0],
                meta_np[:, 1],
                meta_np[:, 2],
                meta_np[:, 3],
            )
            ant_pred = torch.from_numpy(ant_pred_np)
            cos = (ant_pred * ant_vec_true).sum(dim=1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
            ang_all.append(torch.acos(cos))
            theta_true, phi_true = unit_to_theta_phi(ant_vec_true)
            theta_pred, phi_pred = unit_to_theta_phi(ant_pred)
            theta_err.append((theta_pred - theta_true).abs())
            phi_err.append(angle_diff_torch(phi_pred, phi_true).abs())

    ang = torch.cat(ang_all).numpy()
    theta = torch.cat(theta_err).numpy()
    phi = torch.cat(phi_err).numpy()
    return {
        "mae_vec_ang_deg": float(np.rad2deg(ang).mean()),
        "mae_theta_deg": float(np.rad2deg(theta).mean()),
        "mae_phi_deg": float(np.rad2deg(phi).mean()),
    }


def make_loader(ds, shuffle=False, drop_last=False):
    return DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        persistent_workers=NUM_WORKERS > 0,
    )


def save_ckpt(model, train_ds, epoch, metrics, best_val):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "nT": train_ds.nT,
            "epoch": epoch,
            "metrics": metrics,
            "best_val_mae_vec_ang_deg": best_val,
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


def format_metrics(metrics):
    return {k: round(metrics[k], 3) for k in ("mae_vec_ang_deg", "mae_theta_deg", "mae_phi_deg")}


def test_only():
    val_ds = AngleDataset(*build_index(VAL_RUNS))
    model = TrainAngle(val_ds.nT).to(DEVICE)
    ckpt = load_ckpt(model, CKPT_PATH)
    print(
        "[CKPT]",
        {
            "epoch": ckpt.get("epoch"),
            "best_val_mae_vec_ang_deg": ckpt.get("best_val_mae_vec_ang_deg"),
            "train_runs": ckpt.get("train_runs"),
            "val_runs": ckpt.get("val_runs"),
            "test_runs": ckpt.get("test_runs"),
            "max_steps_per_epoch": ckpt.get("max_steps_per_epoch"),
        },
    )
    print("[RELOAD val]", format_metrics(evaluate(model, make_loader(val_ds))))

    all_ds = AngleDataset(*build_index(TEST_RUNS))
    for run in TEST_RUNS:
        run_ds = AngleDataset(*build_index([run]))
        run_loader = DataLoader(run_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        print(f"[TEST run{run}]", format_metrics(evaluate(model, run_loader)))
    print("[TEST all runs]", format_metrics(evaluate(model, make_loader(all_ds))))


def main():
    set_seed()
    train_ds = AngleDataset(*build_index(TRAIN_RUNS))
    val_ds = AngleDataset(*build_index(VAL_RUNS))
    tr_loader = make_loader(train_ds, shuffle=True, drop_last=True)
    va_loader = make_loader(val_ds)

    model = TrainAngle(train_ds.nT).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=LR_PATIENCE)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP_ENABLED)
    best_val, bad_epochs = float("inf"), 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        sums = {"loss": 0.0, "mean_dot": 0.0}
        steps = 0
        for step, (x, _, body_vec_true, _, _) in enumerate(tr_loader, start=1):
            x = x.to(DEVICE, non_blocking=PIN_MEMORY)
            body_vec_true = body_vec_true.to(DEVICE, non_blocking=PIN_MEMORY)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=AMP_ENABLED):
                pred = model(x)
                loss, parts = unit_vector_loss(pred, body_vec_true)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            scaler.step(opt)
            scaler.update()

            sums["loss"] += loss.item()
            sums["mean_dot"] += parts["mean_dot"].item()
            steps = step
            if step % LOG_EVERY == 0:
                print(
                    f"epoch {epoch:02d} step {step:05d} loss {sums['loss']/LOG_EVERY:.4f} "
                    f"(mean_dot {sums['mean_dot']/LOG_EVERY:.4f})"
                )
                sums = dict.fromkeys(sums, 0.0)
            if step >= MAX_STEPS_PER_EPOCH:
                break

        metrics = evaluate(model, va_loader)
        sched.step(metrics["mae_vec_ang_deg"])
        print(f"epoch {epoch:02d} steps {steps:04d} lr {opt.param_groups[0]['lr']:.2e} VAL: {format_metrics(metrics)}")
        if metrics["mae_vec_ang_deg"] < best_val:
            best_val, bad_epochs = metrics["mae_vec_ang_deg"], 0
            save_ckpt(model, train_ds, epoch, metrics, best_val)
            print(f"saved best -> {MODEL_OUT}")
        else:
            bad_epochs += 1
            if bad_epochs >= EARLY_STOP_PATIENCE:
                print(f"early stop at epoch {epoch:02d}")
                break

    print("done. best val mae_vec_ang_deg =", best_val)


if __name__ == "__main__":
    test_only() if DO_TEST_ONLY else main()
