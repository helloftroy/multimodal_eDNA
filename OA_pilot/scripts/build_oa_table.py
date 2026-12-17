"""Unify the GOMECC-3 (2017) and GOMECC-4 (2021) surface carbonate-chemistry data into one table.

Inputs (NCEI OCADS, downloaded to OA_pilot/data/raw/ by hand, see README):
  gomecc4_0286818/33RO20210913_GOMECC_4_UW_surface_data.xlsx   underway (UW) + CTD surface bottles
  gomecc3_0188978/33RO20170718_GOMECC_3_data_underway.xlsx     underway (UW) samples
  gomecc3_0188978/G01_GOMECC3R.xlsx (sheet 'CTD data')         CTD bottles; shallowest bottle <= 10 m per station

Output: OA_pilot/data/oa_surface.csv, one row per surface sample. Values with a WOCE flag other
than 2 (good) or 6 (mean of replicates) are set to NaN. pH is as measured (total scale, at TEMP_PH ~25 C) and fCO2/pCO2 at
20 C, i.e. not in situ; in-situ pH and aragonite saturation are computed later with PyCO2SYS.

GOMECC-1 (2007) and GOMECC-2 (2012) are not used: they predate Sentinel-3 (2016).
GOMECC-1/2/3/4 never went further north than ~30 N: this is a Gulf of Mexico (+ Florida Straits) set.

  python OA_pilot/scripts/build_oa_table.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
COLUMNS = [
    "oa_id", "cruise", "type", "station", "time_utc", "lat", "lon", "depth_m",
    "temp_c", "salinity", "oxygen_umol_kg", "dic_umol_kg", "ta_umol_kg",
    "ph_total_meas", "ph_temp_c", "fco2_uatm_meas", "fco2_temp_c", "co3_umol_kg",
    "nitrate_nitrite_umol_kg", "phosphate_umol_kg", "silicate_umol_kg",
]


def good(values: pd.Series, flags: pd.Series | None) -> pd.Series:
    v = pd.to_numeric(values, errors="coerce").where(lambda s: s > -998)
    if flags is not None:
        v = v.where(pd.to_numeric(flags, errors="coerce").isin([2, 6]))  # 2 good, 6 mean of replicates
    return v


def hhmmss(v) -> str:
    """GOMECC-4 TIME_UTC mixes datetime.time, HHMM integers (CTD rows), strings, and Excel's
    1900-01-01 00:00 for midnight (the row's DATE_UTC is already the new day)."""
    if hasattr(v, "hour"):
        return f"{v.hour:02d}:{v.minute:02d}:{getattr(v, 'second', 0):02d}"
    s = str(v).strip()
    if ":" in s:
        parts = (s.split(":") + ["0", "0"])[:3]
        return ":".join(f"{int(float(x)):02d}" for x in parts)
    n = int(float(s))
    return f"{n // 100:02d}:{n % 100:02d}:00"


def gomecc4(raw: Path) -> pd.DataFrame:
    d = pd.read_excel(raw / "gomecc4_0286818/33RO20210913_GOMECC_4_UW_surface_data.xlsx", header=0, skiprows=[1])
    date = d["DATE_UTC"].astype(int).astype(str)
    time = pd.to_datetime(date + " " + d["TIME_UTC"].map(hhmmss), format="%Y%m%d %H:%M:%S", utc=True)
    out = pd.DataFrame({
        "oa_id": "G4_" + d["Type"].astype(str) + "_" + d["Sample_ID"].astype(str),
        "cruise": "GOMECC4",
        "type": d["Type"].astype(str),
        "station": d["Sample_ID"].astype(str),
        "time_utc": time,
        "lat": d["LATITUDE_DEC_N"], "lon": d["LONGITUDE_DEC_E"], "depth_m": d["DEPTH_METER"],
        "temp_c": good(d["TSG_temperature"], None),
        "salinity": good(d["TSG_SAL_PSS78"], None),
        "oxygen_umol_kg": good(d["OXYGEN_UMOL_KG"], d["OXYGEN_FLAG_W"]),
        "dic_umol_kg": good(d["DIC_UMOL_KG"], d["DIC_FLAG_W"]),
        "ta_umol_kg": good(d["TA_UMOL_KG"], d["TA_FLAG_W"]),
        "ph_total_meas": good(d["pH_TS_ meas"], d["PH_TS_FLAG_W"]),
        "ph_temp_c": good(d["TEMP_PH_DEG_K"], None) - 273.15,
        "fco2_uatm_meas": good(d["fCO2_measured_UATM"], d["fCO2_FLAG_W"]),
        "fco2_temp_c": good(d["temp_fCO2"], None),
        "co3_umol_kg": good(d["Carbonate_measured_UMOL_KG"], d["CARBONATE_FLAG_W"]),
        "nitrate_nitrite_umol_kg": good(d["NITRATE_and_NITRITE_UMOL_KG"], d["NITRATE_and_NITRITE_FLAG_W"]),
        "phosphate_umol_kg": good(d["PHOSPHATE_UMOL_KG"], d["PHOSPHATE_FLAG_W"]),
        "silicate_umol_kg": good(d["SILICATE_UMOL_KG"], d["SILICATE_FLAG_W"]),
    })
    return out


def gomecc3_uw(raw: Path) -> pd.DataFrame:
    d = pd.read_excel(raw / "gomecc3_0188978/33RO20170718_GOMECC_3_data_underway.xlsx", header=3, skiprows=[4])
    d = d[d["Sample #"].astype(str).str.startswith("UW")]
    start = pd.to_datetime(d["Start"], utc=True)
    end = pd.to_datetime(d["End"], utc=True)
    return pd.DataFrame({
        "oa_id": "G3_UW_" + d["Sample #"].astype(str).str.replace("UW-", "", regex=False),
        "cruise": "GOMECC3",
        "type": "UW",
        "station": d["Sample #"].astype(str),
        "time_utc": start + (end - start) / 2,
        "lat": d["Latitude"], "lon": d["Longitude"], "depth_m": 5.0,  # ship's intake
        "temp_c": good(d["SST"], d["SST Flag"]),
        "salinity": good(d["Salinity"], d["S Flag"]),
        "oxygen_umol_kg": good(d["OXYGEN"], d["OXYGEN_FLAG_W"]),
        "dic_umol_kg": good(d["DIC"], d["DIC_FLAG_W"]),
        "ta_umol_kg": good(d["TA"], d["TA_FLAG_W"]),
        "ph_total_meas": good(d["PH_TOT"], d["PH_TOT_FLAG_W"]),
        "ph_temp_c": 25.0,  # GOMECC-3 UW pH reported at 25 C (CTD sheet: TMP_PH_DEG_C = 25)
        "fco2_uatm_meas": good(d["pCO2_uatm-20C"], d["pCO2 Flag"]),
        "fco2_temp_c": 20.0,
        "co3_umol_kg": good(d["CARBONATE"], d["CARBONATE_FLAG_W"]),
        "nitrate_nitrite_umol_kg": good(d["NITRATE_NITRITE"], d["NITRATE_NITRITE_FLAG_W"]),
        "phosphate_umol_kg": good(d["PHOSPHATE"], d["PHOSPHATE_FLAG_W"]),
        "silicate_umol_kg": good(d["SILICATE"], d["SILICATE_FLAG_W"]),
    })


def gomecc3_ctd(raw: Path, max_depth: float) -> pd.DataFrame:
    d = pd.read_excel(raw / "gomecc3_0188978/G01_GOMECC3R.xlsx", sheet_name="CTD data")
    d = d.loc[d.groupby("STATION_ID")["DEPTH_METER"].idxmin()]
    d = d[d["DEPTH_METER"] <= max_depth]
    time = pd.to_datetime(pd.to_datetime(d["DATE_UTC"]).dt.strftime("%Y-%m-%d") + " " + d["TIME_UTC"].astype(str), utc=True)
    sal = good(d["SALINITY_PSS-78"], d["SALINITY_FLAG_W"]).fillna(good(d["CTDSAL_PSS-78"], d["CTDSAL_FLAG_W"]))
    return pd.DataFrame({
        "oa_id": "G3_CTD_" + d["STATION_ID"].astype(str),
        "cruise": "GOMECC3",
        "type": "CTD",
        "station": d["STATION_ID"].astype(str),
        "time_utc": time,
        "lat": d["LATITUDE_DEC_DEG"], "lon": d["LONGITUDE_DEC_DEG"], "depth_m": d["DEPTH_METER"],
        "temp_c": good(d["CTDTMP_ITS-90_DEG_C"], d["CTDTMP_FLAG_W"]),
        "salinity": sal,
        "oxygen_umol_kg": good(d["OXYGEN_UMOL_KG"], d["OXYGEN_FLAG_W"]),
        "dic_umol_kg": good(d["DIC_UMOL_KG"], d["DIC_FLAG_W"]),
        "ta_umol_kg": good(d["TA_UMOL_KG"], d["TA_FLAG_W"]),
        "ph_total_meas": good(d["PH_TOT_MEA"], d["PH_TOT_FLAG_W"]),
        "ph_temp_c": good(d["TMP_PH_DEG_C"], None),
        "fco2_uatm_meas": good(d["PCO2_MEA_UATM"], d["PCO2_FLAG_W"]),
        "fco2_temp_c": good(d["TMP_PCO2_DEG_C"], None),
        "co3_umol_kg": good(d["CARBONATE_UMOL_KG"], d["CARBONATE_FLAG_W"]),
        "nitrate_nitrite_umol_kg": good(d["NITRATE_NITRITE_UMOL_KG"], d["NITRATE_NITRITE_FLAG_W"]),
        "phosphate_umol_kg": good(d["PHOSPHATE_UMOL_KG"], d["PHOSPHATE_FLAG_W"]),
        "silicate_umol_kg": good(d["SILICATE_UMOL_KG"], d["SILICATE_FLAG_W"]),
    })


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", type=Path, default=HERE / "data" / "raw")
    p.add_argument("--out-csv", type=Path, default=HERE / "data" / "oa_surface.csv")
    p.add_argument("--ctd-max-depth", type=float, default=10.0, help="Shallowest GOMECC-3 bottle must be this shallow (m).")
    a = p.parse_args()
    df = pd.concat([gomecc4(a.raw_dir), gomecc3_uw(a.raw_dir), gomecc3_ctd(a.raw_dir, a.ctd_max_depth)], ignore_index=True)
    df = df.dropna(subset=["lat", "lon", "time_utc"])
    assert df["oa_id"].is_unique, df["oa_id"][df["oa_id"].duplicated()].tolist()
    df["time_utc"] = df["time_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    df = df[COLUMNS]
    a.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out_csv, index=False, float_format="%.6g")
    print(f"Wrote {a.out_csv}: {len(df)} rows")
    print(df.groupby(["cruise", "type"]).agg(n=("oa_id", "size"), ta=("ta_umol_kg", "count"), dic=("dic_umol_kg", "count"),
                                             ph=("ph_total_meas", "count"), fco2=("fco2_uatm_meas", "count")).to_string())
    print(df[["lat", "lon"]].agg(["min", "max"]).to_string())


if __name__ == "__main__":
    main()
