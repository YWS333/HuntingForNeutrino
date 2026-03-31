#!/usr/bin/env python3
"""Compare raw and interpolated waveform maps for the same run/event."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

import antgeom


INTERP_DIR = Path("interp_out_v2")
RAW_DIR = Path("flight2016/hdf5")
OUT_DIR = Path("interp_compare_out")

RUN_CACHE: dict[int, dict] = {}
RAW_CACHE: dict[int, dict] = {}


def infer_dtype(path: Path, shape: tuple[int, ...]) -> np.dtype:
    n_elem = int(np.prod(shape))
    bytes_per_elem = path.stat().st_size // n_elem
    dtype = {1: np.uint8, 2: np.int16, 4: np.float32, 8: np.float64}.get(bytes_per_elem)
    if dtype is None:
        raise ValueError(f"Cannot infer dtype for {path}: bytes/elem={bytes_per_elem}")
    return np.dtype(dtype)


def open_run_interp(run: int) -> dict:
    if run in RUN_CACHE:
        return RUN_CACHE[run]

    meta_path = INTERP_DIR / f"run{run}_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing interpolated metadata: {meta_path}")

    meta = json.loads(meta_path.read_text())
    n_events = int(meta["n_events"])
    n_ant = int(meta["n_ant"])
    n_t = int(meta["nT"])
    shape = (n_events, n_ant, n_t)
    files = meta["files"]

    h_path = INTERP_DIR / files["H_mmap"]
    v_path = INTERP_DIR / files["V_mmap"]
    h_map = np.memmap(h_path, dtype=infer_dtype(h_path, shape), mode="r", shape=shape)
    v_map = np.memmap(v_path, dtype=infer_dtype(v_path, shape), mode="r", shape=shape)
    evnums = np.load(INTERP_DIR / files["eventNumbers"]).astype(np.int64)
    labels = np.load(INTERP_DIR / files["labels"]).astype(np.int64)

    out = {
        "meta": meta,
        "H": h_map,
        "V": v_map,
        "evnums": evnums,
        "labels": labels,
    }
    RUN_CACHE[run] = out
    return out


def open_run_raw(run: int) -> dict:
    if run in RAW_CACHE:
        return RAW_CACHE[run]

    run_dir = RAW_DIR / f"run{run}"
    event_path = run_dir / f"event{run}.hdf5"
    header_path = run_dir / f"header{run}.hdf5"
    if not event_path.exists():
        raise FileNotFoundError(f"Missing raw event file: {event_path}")
    if not header_path.exists():
        raise FileNotFoundError(f"Missing raw header file: {header_path}")

    event_file = h5py.File(event_path, "r")
    header_file = h5py.File(header_path, "r")
    run_group = event_file[f"run{run}"]
    header_group = header_file[f"run{run}"]
    time_values = np.asarray(event_file["calib"]["timeValues"])

    out = {
        "event_file": event_file,
        "header_file": header_file,
        "run_group": run_group,
        "header_group": header_group,
        "time_values": time_values,
    }
    RAW_CACHE[run] = out
    return out


def get_times_and_millivolts(ev_group, time_values: np.ndarray):
    data_ds = ev_group["data"]
    adc_offset = np.asarray(data_ds.attrs["adcOffset"])
    mv_scale = np.asarray(data_ds.attrs["mvScale"])
    valid_time_inds = np.asarray(data_ds.attrs["validTimeInds"])
    chips = np.asarray(data_ds.attrs["chips"])
    data = np.asarray(data_ds)

    adc_offset = adc_offset.reshape(adc_offset.shape[0], adc_offset.shape[1], -1)
    mv_scale = mv_scale.reshape(mv_scale.shape[0], mv_scale.shape[1], -1)
    data = mv_scale * (data - adc_offset)

    times = np.zeros((12, 9, 250), dtype=np.float32)
    n_valid = np.zeros((12, 9), dtype=np.int32)
    for surf in range(12):
        start, stop = valid_time_inds[surf]
        chunk = time_values[surf][chips[surf]][start:stop]
        n = stop - start
        for chan in range(9):
            times[surf, chan, :n] = chunk - chunk[0]
            n_valid[surf, chan] = n
    return n_valid, times.astype(np.float32), data.astype(np.float32)


def build_raw_pol_images(times: np.ndarray, data: np.ndarray, geom: antgeom.AntGeom, pol: str):
    chan_map = geom.vAntToChan if pol == "V" else geom.hAntToChan
    voltage = np.zeros((48, 250), dtype=np.float32)
    time_img = np.zeros((48, 250), dtype=np.float32)
    for ant in range(48):
        surf = geom.antToSurfMap[ant]
        chan = chan_map[ant]
        voltage[ant] = data[surf, chan]
        time_img[ant] = times[surf, chan]
    return voltage, time_img


def find_interp_event_index(run: int, event_number: int) -> int:
    run_data = open_run_interp(run)
    matches = np.where(run_data["evnums"] == int(event_number))[0]
    if matches.size == 0:
        raise KeyError(f"eventNumber {event_number} not found in interpolated run{run}")
    return int(matches[0])


def waveform_feature_score(img: np.ndarray) -> float:
    return float(np.nanpercentile(np.abs(img), 99.0))


def pick_default_event(run: int) -> int:
    raw = open_run_raw(run)
    interp = open_run_interp(run)
    header = raw["header_group"]
    event_numbers = np.asarray(header["eventNumber"]).astype(np.int64)
    interp_lookup = {int(evnum): i for i, evnum in enumerate(interp["evnums"])}

    is_wais = None
    if "isWAIS" in header:
        is_wais = np.asarray(header["isWAIS"]).astype(bool)
    elif "isWAISH" in header:
        is_wais = np.asarray(header["isWAISH"]).astype(bool)

    common_events = [int(evnum) for evnum in event_numbers if int(evnum) in interp_lookup]
    if not common_events:
        raise RuntimeError(f"No common event found between raw and interpolated data for run {run}")

    if is_wais is not None:
        wais_events = [int(evnum) for evnum in event_numbers[is_wais] if int(evnum) in interp_lookup]
        if wais_events:
            common_events = wais_events

    best_event = None
    best_score = None
    for event_number in common_events:
        idx = interp_lookup[event_number]
        v_score = waveform_feature_score(np.asarray(interp["V"][idx], dtype=np.float32))
        h_score = waveform_feature_score(np.asarray(interp["H"][idx], dtype=np.float32))
        score = (min(v_score, h_score), 0.5 * (v_score + h_score))
        if best_score is None or score > best_score:
            best_event = event_number
            best_score = score

    return int(best_event)


def load_event_pair(run: int, event_number: int):
    raw = open_run_raw(run)
    interp = open_run_interp(run)
    geom = antgeom.AntGeom()

    event_key = f"ev_{int(event_number)}"
    if event_key not in raw["run_group"]:
        raise KeyError(f"{event_key} not found in raw event file for run {run}")

    _, times, data = get_times_and_millivolts(raw["run_group"][event_key], raw["time_values"])
    raw_v, raw_v_time = build_raw_pol_images(times, data, geom, "V")
    raw_h, raw_h_time = build_raw_pol_images(times, data, geom, "H")

    interp_idx = find_interp_event_index(run, event_number)
    interp_v = np.asarray(interp["V"][interp_idx], dtype=np.float32)
    interp_h = np.asarray(interp["H"][interp_idx], dtype=np.float32)

    return {
        "raw_v": raw_v,
        "raw_h": raw_h,
        "raw_v_time": raw_v_time,
        "raw_h_time": raw_h_time,
        "interp_v": interp_v,
        "interp_h": interp_h,
        "interp_idx": interp_idx,
    }


def symmetric_limits(*arrays: np.ndarray, clip: float | None, quantile: float = 99.5):
    if clip is not None:
        vmax = float(abs(clip))
    else:
        vmax = max(float(np.nanpercentile(np.abs(arr), quantile)) for arr in arrays)
    return -vmax, vmax


def plot_comparison(
    run: int, event_number: int, out_dir: Path, clip: float | None, pol_mode: str
):
    pair = load_event_pair(run, event_number)
    out_dir.mkdir(parents=True, exist_ok=True)

    vmin_v, vmax_v = symmetric_limits(pair["raw_v"], pair["interp_v"], clip=clip)
    vmin_h, vmax_h = symmetric_limits(pair["raw_h"], pair["interp_h"], clip=clip)

    if pol_mode == "both":
        fig, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
        panels = [
            (0, 0, pair["raw_v"], "Raw V Voltage", "Time Sample", (vmin_v, vmax_v)),
            (0, 1, pair["interp_v"], "Interpolated V Voltage", "Global Time Index", (vmin_v, vmax_v)),
            (0, 2, pair["raw_v_time"], "Raw V Time Map", "Time Sample", None),
            (1, 0, pair["raw_h"], "Raw H Voltage", "Time Sample", (vmin_h, vmax_h)),
            (1, 1, pair["interp_h"], "Interpolated H Voltage", "Global Time Index", (vmin_h, vmax_h)),
            (1, 2, pair["raw_h_time"], "Raw H Time Map", "Time Sample", None),
        ]
    else:
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), constrained_layout=True)
        axes = np.asarray([axes])
        key = pol_mode.lower()
        limits = (vmin_v, vmax_v) if pol_mode == "V" else (vmin_h, vmax_h)
        panels = [
            (0, 0, pair[f"raw_{key}"], f"Raw {pol_mode} Voltage", "Time Sample", limits),
            (0, 1, pair[f"interp_{key}"], f"Interpolated {pol_mode} Voltage", "Global Time Index", limits),
            (0, 2, pair[f"raw_{key}_time"], f"Raw {pol_mode} Time Map", "Time Sample", None),
        ]

    for row, col, img, title, xlabel, limits in panels:
        ax = axes[row, col]
        is_time_map = "Time Map" in title
        kwargs = {
            "aspect": "auto",
            "origin": "lower",
            "interpolation": "nearest",
            "cmap": "magma" if is_time_map else "RdBu_r",
        }
        if limits is not None:
            kwargs["vmin"], kwargs["vmax"] = limits
        ax.imshow(img, **kwargs)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Antenna Index")

    fig.suptitle(
        f"Run {run}, Event Number {event_number}  |  Raw Vs Interpolated"
        f"  |  Interp Event Index {pair['interp_idx']}",
        fontsize=15,
    )

    out_path = out_dir / f"run{run}_event{event_number}_raw_vs_interp.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot the same run/event before and after interpolation."
    )
    parser.add_argument("--run", type=int, required=True, help="Run number, e.g. 148")
    parser.add_argument(
        "--event-number",
        type=int,
        default=None,
        help="eventNumber to plot. If omitted, the script picks a common event automatically.",
    )
    parser.add_argument(
        "--interp-dir", type=Path, default=INTERP_DIR, help="Directory containing interp_out_v2"
    )
    parser.add_argument(
        "--raw-dir", type=Path, default=RAW_DIR, help="Directory containing flight2016/hdf5"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=OUT_DIR, help="Directory to save comparison figures"
    )
    parser.add_argument(
        "--clip",
        type=float,
        default=None,
        help="Optional symmetric voltage clip, e.g. 60 for [-60, 60] mV",
    )
    parser.add_argument(
        "--pol",
        choices=["V", "H", "both"],
        default="both",
        help="Plot only V, only H, or both polarizations.",
    )
    return parser.parse_args()


def main():
    global INTERP_DIR, RAW_DIR
    args = parse_args()
    INTERP_DIR = args.interp_dir
    RAW_DIR = args.raw_dir

    if not INTERP_DIR.exists():
        raise FileNotFoundError(f"Missing interpolation directory: {INTERP_DIR.resolve()}")
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Missing raw HDF5 directory: {RAW_DIR.resolve()}")

    event_number = args.event_number if args.event_number is not None else pick_default_event(args.run)
    out_path = plot_comparison(args.run, event_number, args.out_dir, args.clip, args.pol)

    print(f"saved: {out_path}")
    print(f"run={args.run}, eventNumber={event_number}")


if __name__ == "__main__":
    main()
