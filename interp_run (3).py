import json
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
import antgeom

# ============================================================
# Config
# ============================================================
OUT = Path("interp_out_v2")
OUT.mkdir(exist_ok=True)

T_GLOBAL_PATH = OUT / "t_global.npy"
if not T_GLOBAL_PATH.exists():
    raise RuntimeError("t_global.npy not found. Run build_global_time_axis_v2.py first.")

t_global = np.load(T_GLOBAL_PATH).astype(np.float32)
T0 = int(t_global.size)

HEADER_FIELDS_TRY = ["heading", "latitude", "longitude", "altitude"]


# ============================================================
# TODO 1: paste from balloonHdf5EventReader.ipynb
# ============================================================
def getTimesAndMillivolts(evgr, timeValues):
    adcOffset=np.array(evgr['data'].attrs['adcOffset'])
    mvScale=np.array(evgr['data'].attrs['mvScale'])
    timeOffset=np.array(evgr['data'].attrs['timeOffset'])
    timeScale=np.array(evgr['data'].attrs['timeScale'])
    validTimeInds=np.array(evgr['data'].attrs['validTimeInds'])
    chips=np.array(evgr['data'].attrs['chips'])
    data=np.array(evgr['data'])
    adcOffset= np.reshape(adcOffset, (adcOffset.shape[0], adcOffset.shape[1],-1))
    mvScale= np.reshape(mvScale, (mvScale.shape[0], mvScale.shape[1],-1))
    timeOffset= np.reshape(timeOffset, (timeOffset.shape[0], timeOffset.shape[1],-1))
    timeScale= np.reshape(timeScale, (timeScale.shape[0], timeScale.shape[1],-1))
    
    #print(chips)
    data=mvScale*(data-adcOffset)
    times=np.zeros((12,9,250))  #Times for all the waveforms
    N=np.zeros((12,9),dtype=int)
    for surf in range(12):
        for chan in range(9):
            times[surf][chan][0:validTimeInds[surf][1]-validTimeInds[surf][0]]=timeValues[surf][chips[surf]][validTimeInds[surf][0]:validTimeInds[surf][1]]
            times[surf][chan][:]=times[surf][chan][:]-times[surf][chan][0]
            N[surf][chan]=validTimeInds[surf][1]-validTimeInds[surf][0]
  
    #times=(times*timeScale)+timeOffset
    return N,times,data


# ============================================================
# TODO 2: paste advisor's AntGeom class
# ============================================================

geom = antgeom.AntGeom()


# ============================================================
# Label logic: 0 / 1 / 2
# ============================================================
def make_label(isWAIS: bool, isWAISH: bool):
    if isWAIS and isWAISH:
        return 1, True   # conflict, choose WAIS
    if isWAIS:
        return 1, False
    if isWAISH:
        return 2, False
    return 0, False


# ============================================================
# Fast linear interpolation helpers
# ============================================================
def precompute_interp_map(t_src, t_tgt):
    t_src = np.asarray(t_src, dtype=np.float64)
    t_tgt = np.asarray(t_tgt, dtype=np.float64)

    j1 = np.searchsorted(t_src, t_tgt, side="left")
    mask = (j1 > 0) & (j1 < t_src.size)

    j1 = np.clip(j1, 1, t_src.size - 1)
    j0 = j1 - 1

    denom = t_src[j1] - t_src[j0]
    denom = np.where(denom == 0, 1.0, denom)
    w = ((t_tgt - t_src[j0]) / denom).astype(np.float32)

    return j0.astype(np.int32), j1.astype(np.int32), w, mask


def apply_interp(y_src, j0, j1, w, mask):
    y = (1.0 - w) * y_src[j0] + w * y_src[j1]
    out = np.zeros((w.size,), dtype=np.float32)
    out[mask] = y[mask]
    return out


# ============================================================
# Core: interpolate one run (parallel-safe)
# ============================================================
def interp_one_run(run: int):
    meta_final = OUT / f"run{run}_meta.json"

    # --------- skip already done ----------
    if meta_final.exists():
        try:
            m = json.loads(meta_final.read_text())
            if m.get("status") == "done":
                print(f"run{run}: already done, skip.")
                return
        except Exception:
            pass

    ev_path = Path(f"flight2016/hdf5/run{run}/event{run}.hdf5")
    hd_path = Path(f"flight2016/hdf5/run{run}/header{run}.hdf5")

    with h5py.File(ev_path, "r") as fev, h5py.File(hd_path, "r") as fhd:
        rungr = fev[f"run{run}"]
        headgr = fhd[f"run{run}"]
        timeValues = np.asarray(fev["calib"]["timeValues"])

        event_numbers = headgr["eventNumber"][:].astype(np.int64)
        isWAIS  = headgr["isWAIS"][:].astype(bool)
        isWAISH = headgr["isWAISH"][:].astype(bool)

        nE = int(event_numbers.size)
        nA = 48

        # ---------- header csv ----------
        cols = {
            "eventNumber": event_numbers,
            "isWAIS": isWAIS.astype(np.int8),
            "isWAISH": isWAISH.astype(np.int8),
        }
        for k in HEADER_FIELDS_TRY:
            if k in headgr:
                cols[k] = headgr[k][:]
        header_csv = OUT / f"run{run}_header.csv"
        pd.DataFrame(cols).to_csv(header_csv, index=False)

        # ---------- labels ----------
        labels = np.zeros((nE,), dtype=np.uint8)
        conflicts = []

        # ---------- memmap (tmp) ----------
        H_tmp = OUT / f"run{run}_H.mmap.tmp"
        V_tmp = OUT / f"run{run}_V.mmap.tmp"
        H_fin = OUT / f"run{run}_H.mmap"
        V_fin = OUT / f"run{run}_V.mmap"

        for p in [H_tmp, V_tmp]:
            if p.exists():
                p.unlink()

        H = np.memmap(H_tmp, dtype=np.float32, mode="w+", shape=(nE, nA, T0))
        V = np.memmap(V_tmp, dtype=np.float32, mode="w+", shape=(nE, nA, T0))

        # ---------- mappings ----------
        ant_surf = np.asarray(geom.antToSurfMap, dtype=np.int32)
        ant_vch  = np.asarray(geom.vAntToChan,  dtype=np.int32)
        ant_hch  = np.asarray(geom.hAntToChan,  dtype=np.int32)

        interp_cache = {}

        try:
            for i, evnum in enumerate(event_numbers):
                key = f"ev_{int(evnum)}"
                if key not in rungr:
                    continue

                y, bad = make_label(isWAIS[i], isWAISH[i])
                labels[i] = y
                if bad:
                    conflicts.append((run, int(evnum)))

                _, times, data = getTimesAndMillivolts(rungr[key], timeValues)

                surf_maps = {}
                for surf in np.unique(ant_surf):
                    t_src = np.asarray(times[surf][0], dtype=np.float32)
                    if t_src.size < 2:
                        continue

                    cache_key = (run, surf, t_src.size, float(t_src[0]), float(t_src[-1]))
                    if cache_key not in interp_cache:
                        interp_cache[cache_key] = precompute_interp_map(t_src, t_global)

                    surf_maps[surf] = interp_cache[cache_key]

                for a in range(48):
                    surf = ant_surf[a]
                    if surf not in surf_maps:
                        continue
                    j0, j1, w, mask = surf_maps[surf]

                    V[i, a] = apply_interp(
                        np.asarray(data[surf][ant_vch[a]], dtype=np.float32),
                        j0, j1, w, mask
                    )
                    H[i, a] = apply_interp(
                        np.asarray(data[surf][ant_hch[a]], dtype=np.float32),
                        j0, j1, w, mask
                    )

                if i > 0 and i % 2000 == 0:
                    print(f"run{run}: processed {i}/{nE}")

            # ---------- flush & rename ----------
            H.flush(); V.flush()
            H_tmp.replace(H_fin)
            V_tmp.replace(V_fin)

            np.save(OUT / f"run{run}_labels.npy", labels)
            np.save(OUT / f"run{run}_eventNumbers.npy", event_numbers)

            meta = dict(
                run=run,
                status="done",
                n_events=nE,
                n_ant=nA,
                nT=T0,
                files=dict(
                    t_global="t_global.npy",
                    H_mmap=H_fin.name,
                    V_mmap=V_fin.name,
                    labels=f"run{run}_labels.npy",
                    eventNumbers=f"run{run}_eventNumbers.npy",
                    header_csv=header_csv.name,
                ),
            )

            meta_tmp = OUT / f"run{run}_meta.json.tmp"
            meta_tmp.write_text(json.dumps(meta, indent=2))
            meta_tmp.replace(meta_final)

            if conflicts:
                with open(OUT / "conflicts.csv", "a") as f:
                    for r, e in conflicts:
                        f.write(f"{r},{e}\n")

            print(f"run{run}: done.")

        except Exception:
            # clean tmp on failure
            for p in [H_tmp, V_tmp]:
                if p.exists():
                    p.unlink()
            raise


# ============================================================
# CLI
# ============================================================
def main():
    import sys
    if len(sys.argv) != 2:
        print("Usage: python -u interp_run.py <run>")
        raise SystemExit(2)
    interp_one_run(int(sys.argv[1]))


if __name__ == "__main__":
    main()
