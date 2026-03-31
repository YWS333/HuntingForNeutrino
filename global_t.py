import json
from pathlib import Path
import numpy as np
import h5py

print(">>> global_t.py started")

OUT = Path("interp_out_v2")
OUT.mkdir(exist_ok=True)

# 先用你目前的 90–96；后续要全跑就改这里
RUNS = list(range(122, 126))
SAMPLE_EVENTS_PER_RUN = 50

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
    
    print(chips)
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

def per_run_time_stats(run: int):
    ev_path = Path(f"flight2016/hdf5/run{run}/event{run}.hdf5")
    hd_path = Path(f"flight2016/hdf5/run{run}/header{run}.hdf5")

    with h5py.File(ev_path, "r") as fev, h5py.File(hd_path, "r") as fhd:
        rungr = fev[f"run{run}"]
        headgr = fhd[f"run{run}"]
        timeValues = np.asarray(fev["calib"]["timeValues"])

        event_numbers = headgr["eventNumber"][:].astype(np.int64)
        if event_numbers.size == 0:
            raise RuntimeError(f"run{run}: no events in header")

        # 均匀抽样一小批 event 来估计时间范围和 dt
        idx = np.linspace(0, event_numbers.size - 1, SAMPLE_EVENTS_PER_RUN).astype(int)
        sample = event_numbers[idx]

        dt_list = []
        tmin_list = []
        tmax_list = []

        for evnum in sample:
            key = f"ev_{int(evnum)}"
            if key not in rungr:
                continue

            evgr = rungr[key]
            times = getTimesAndMillivolts(evgr, timeValues)[1]

            # flatten all channel time arrays
            all_t = []
            for surf in range(len(times)):
                for ch in range(len(times[surf])):
                    t = np.asarray(times[surf][ch])
                    if t.size > 2:
                        all_t.append(t)
                        dt_list.append(float(np.median(np.diff(t))))

            if not all_t:
                continue

            tmin_list.append(min(t[0] for t in all_t))
            tmax_list.append(max(t[-1] for t in all_t))

        if not dt_list or not tmin_list or not tmax_list:
            raise RuntimeError(f"run{run}: cannot estimate dt/time span (sample too small or missing ev groups)")

        # 用 median 稳健
        dt = float(np.median(dt_list))
        tmin = float(np.min(tmin_list))
        tmax = float(np.max(tmax_list))
        return dt, tmin, tmax

def main():
    dts, tmins, tmaxs = [], [], []

    for r in RUNS:
        dt, tmin, tmax = per_run_time_stats(r)
        print(f"run{r}: dt~{dt:.6g}, tmin~{tmin:.3f}, tmax~{tmax:.3f}")
        dts.append(dt)
        tmins.append(tmin)
        tmaxs.append(tmax)

    # 全局 dt：用 median（防止个别 run 异常）
    dtg = float(np.median(dts))

    # ===== union（并集）：最早起点 + 最晚终点 =====
    tmin_g = float(np.min(tmins))
    tmax_g = float(np.max(tmaxs))

    # 生成全局时间轴
    # +0.5*dtg 确保包含末端
    t_global = np.arange(tmin_g, tmax_g + 0.5 * dtg, dtg).astype(np.float32)

    np.save(OUT / "t_global.npy", t_global)

    meta = dict(
        runs=RUNS,
        method="union",
        sample_events=SAMPLE_EVENTS_PER_RUN,
        dt=dtg,
        t_min=tmin_g,
        t_max=tmax_g,
        nT=int(t_global.size),
        note="Union time axis: out-of-range samples will be padded with 0 during interpolation."
    )
    (OUT / "global_meta.json").write_text(json.dumps(meta, indent=2))

    print("saved:", OUT / "t_global.npy")
    print("nT =", t_global.size, "dt =", dtg, "t_min =", tmin_g, "t_max =", tmax_g)

if __name__ == "__main__":
    main()
