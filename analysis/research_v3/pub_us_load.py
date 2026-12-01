"""미국 공개 데이터(Zenodo 23677824 trip2) 로더: 허용 목록 밖 객체는 거부하는 unpickler로 열고 LTE 칸만 sub_lte.pkl로 저장.
usage: python -I -X utf8 us_load.py <pkl> <outdir>"""
import pickle, re, sys, time
from pathlib import Path

ALLOW = {
    ("pandas.core.frame", "DataFrame"), ("pandas.core.internals.managers", "BlockManager"),
    ("pandas._libs.internals", "_unpickle_block"), ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"),
    ("pandas.core.indexes.base", "_new_Index"), ("pandas.core.indexes.base", "Index"),
    ("pandas.core.indexes.range", "RangeIndex"), ("builtins", "slice"),
}

class Safe(pickle.Unpickler):
    def find_class(self, module, name):
        m2 = module.replace("numpy.core", "numpy._core") if module.startswith("numpy.core") else module
        if (module, name) in ALLOW or (m2, name) in ALLOW:
            import importlib
            try:
                return getattr(importlib.import_module(module), name)
            except ModuleNotFoundError:
                return getattr(importlib.import_module(m2), name)
        raise pickle.UnpicklingError(f"허용 안 된 객체: {module}.{name}")

t = time.time()
with open(sys.argv[1], "rb") as f:
    df = Safe(f).load()
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
print("열림", type(df).__name__, len(df), f"{time.time()-t:.0f}s", flush=True)
KEEP = ["Timestamp", "Operator", "Event Technology", "Event LTE Events", "GPS Speed (km/h)",
        "LTE KPI PCell Serving PCI", "LTE KPI PCell Serving EARFCN(DL)", "LTE KPI PCell Serving Band",
        "LTE KPI PCell Serving RSRP[dBm]", "LTE KPI PCell Serving RSRQ[dB]", "LTE KPI PCell SINR[dB]",
        "LTE KPI PDSCH Throughput[Mbps]", "Smart Phone Smart Throughput Mobile Network DL Throughput [Mbps]",
        "Event A3_LTE", "Event A4_LTE", "Event A5_LTE", "Event A2_LTE", "Periodic_LTE",
        "eventA3_LTE-reportConfigEUTRA", "eventA4_LTE-reportConfigEUTRA", "eventA5_LTE-reportConfigEUTRA",
        "Measconfig_LTE", "Measconfig_LTE-reportConfigEUTRA", "Handover_LTE", "MeasurementReport_LTE"]
import pandas as pd
parts = df if isinstance(df, list) else [df]
subs = []
for run, x in enumerate(parts):
    if not hasattr(x, "shape"):
        continue
    cols = [c for c in KEEP if c in x.columns]
    y = x[cols].copy(); y["run"] = run
    subs.append(y)
sub = pd.concat(subs, ignore_index=True)
print("표", sub.shape, "run 수", len(subs), flush=True)
pd.to_pickle(sub, out / "sub_lte.pkl")
print("저장", out / "sub_lte.pkl", flush=True)
