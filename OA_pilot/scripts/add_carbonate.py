"""Add in-situ carbonate-system variables to data/oa_surface.csv with PyCO2SYS (1.8.x).

Run with a throwaway venv, never miniforge base:
  python -m venv <scratch>/co2venv && <scratch>/co2venv/bin/pip install "PyCO2SYS<2" pandas
  <scratch>/co2venv/bin/python OA_pilot/scripts/add_carbonate.py

Input pair, in order of preference per sample:
  1. TA + DIC
  2. TA + pH (measured, total scale, at ph_temp_c)
  3. DIC + pH
Output conditions: in-situ temperature and salinity, pressure = depth (m ~ dbar).
Constants: carbonic acid Lueker et al. 2000, bisulfate Dickson 1990, total borate Lee et al. 2010.
Silicate and phosphate are used where measured (0 otherwise).

Adds: ph_insitu, omega_ar, omega_ca, fco2_insitu_uatm, co3_insitu_umol_kg, carb_pair.
Writes data/oa_surface_carb.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import PyCO2SYS as pyco2

HERE = Path(__file__).resolve().parents[1]


def main() -> None:
    df = pd.read_csv(HERE / "data" / "oa_surface.csv")
    ta, dic, ph = df["ta_umol_kg"], df["dic_umol_kg"], df["ph_total_meas"]
    pair = np.select([ta.notna() & dic.notna(), ta.notna() & ph.notna() & df["ph_temp_c"].notna(),
                      dic.notna() & ph.notna() & df["ph_temp_c"].notna()], ["ta_dic", "ta_ph", "dic_ph"], "")
    ok = (pair != "") & df["temp_c"].notna() & df["salinity"].notna()
    out = {k: np.full(len(df), np.nan) for k in ["ph_insitu", "omega_ar", "omega_ca", "fco2_insitu_uatm", "co3_insitu_umol_kg"]}
    for name, (p1, p2, t1, t2) in {"ta_dic": ("ta_umol_kg", "dic_umol_kg", 1, 2),
                                   "ta_ph": ("ta_umol_kg", "ph_total_meas", 1, 3),
                                   "dic_ph": ("dic_umol_kg", "ph_total_meas", 2, 3)}.items():
        m = ok & (pair == name)
        if not m.any():
            continue
        s = df[m]
        # pH pairs: input at the measurement temperature; TA+DIC is temperature-independent
        t_in = s["ph_temp_c"].values if "ph" in name else s["temp_c"].values
        r = pyco2.sys(
            par1=s[p1].values, par2=s[p2].values, par1_type=t1, par2_type=t2,
            salinity=s["salinity"].values, temperature=t_in, pressure=0,
            temperature_out=s["temp_c"].values, pressure_out=s["depth_m"].fillna(0).values,
            total_silicate=s["silicate_umol_kg"].fillna(0).values, total_phosphate=s["phosphate_umol_kg"].fillna(0).values,
            opt_pH_scale=1, opt_k_carbonic=10, opt_k_bisulfate=1, opt_total_borate=2,
        )
        out["ph_insitu"][m.values] = r["pH_total_out"]
        out["omega_ar"][m.values] = r["saturation_aragonite_out"]
        out["omega_ca"][m.values] = r["saturation_calcite_out"]
        out["fco2_insitu_uatm"][m.values] = r["fCO2_out"]
        out["co3_insitu_umol_kg"][m.values] = r["CO3_out"]
    for k, v in out.items():
        df[k] = v
    df["carb_pair"] = np.where(ok, pair, "")
    df.to_csv(HERE / "data" / "oa_surface_carb.csv", index=False, float_format="%.6g")
    print(df.groupby(["cruise", "carb_pair"]).size().to_string())
    print(df[list(out)].describe().round(3).to_string())


if __name__ == "__main__":
    main()
