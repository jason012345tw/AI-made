
# -*- coding: utf-8 -*-
"""
Campus microgrid planning with 3 objectives and multiple multi-objective algorithms.

This script is designed to run in Google Colab or any standard Python
environment. It supports:
1. Three objectives
   f1: annualized total cost
   f2: annual grid CO2 emissions
   f3: total grid energy imported, computed as sum_t P_grid_import,t * Delta t
2. Two operating modes
   grid-connected dispatch
   islanded outage scenarios
3. A complete symbol table with units and definitions

Important modeling note
-----------------------
To keep the metaheuristic benchmark practical on Colab, the outer optimizer optimizes
planning variables only:
    X_pv   installed PV capacity [kW]
    E_b    battery energy capacity [kWh]
    P_b    battery power capacity [kW]

For each candidate solution, operation is simulated with a deterministic
energy management policy that enforces the model constraints period by period.
This is a practical GA-based planning workflow for long time-series problems.
"""

from __future__ import annotations

import math
import os
import glob
import random
import zipfile
import copy
from typing import Dict, List, Tuple, Optional, Any, Union, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d


# ---------------------------------------------------------------------------
# Objective column configuration
# ---------------------------------------------------------------------------

F1_OBJECTIVE_COLUMN = "f1_cost_usd_per_year"
F2_OBJECTIVE_COLUMN = "f2_emissions_kg_per_year"
F3_OBJECTIVE_COLUMN = "f3_energy_import_kwh"
OBJECTIVE_COLUMNS = [F1_OBJECTIVE_COLUMN, F2_OBJECTIVE_COLUMN, F3_OBJECTIVE_COLUMN]
LPSP_METRIC_COLUMN = "aggregate_lpsp"


def get_objective_columns(results_df: Optional[pd.DataFrame] = None) -> List[str]:
    """Return the objective columns used by the optimizer and reporting helpers."""
    if results_df is not None and F3_OBJECTIVE_COLUMN not in results_df.columns and "f3_lpsp" in results_df.columns:
        return [F1_OBJECTIVE_COLUMN, F2_OBJECTIVE_COLUMN, "f3_lpsp"]
    return list(OBJECTIVE_COLUMNS)


def get_lpsp_metric_column(results_df: pd.DataFrame) -> Optional[str]:
    """Return the LPSP diagnostic column if available."""
    if LPSP_METRIC_COLUMN in results_df.columns:
        return LPSP_METRIC_COLUMN
    if "f3_lpsp" in results_df.columns:
        return "f3_lpsp"
    return None


# ---------------------------------------------------------------------------
# Symbol table
# ---------------------------------------------------------------------------

def build_symbol_table() -> pd.DataFrame:
    rows = [
        ("T", "Set", "All grid-connected time steps in the planning horizon", "-", "set"),
        ("S", "Set", "Outage scenarios used for islanded reliability evaluation", "-", "set"),
        ("t", "Index", "Grid-connected time-step index", "-", "index"),
        ("s", "Index", "Outage scenario index", "-", "index"),
        ("tau", "Index", "Time-step index inside outage scenario s", "-", "index"),
        ("Delta t", "Parameter", "Length of each time step", "h", "For 15-minute data use 0.25; for hourly data use 1.0"),
        ("L_t", "Parameter", "Campus electrical load at time t", "kW", "Total campus load unless EV is modeled separately"),
        ("Q_t", "Parameter", "Reactive power load at time t", "kvar", "Optional from ProcessedData.csv; not used in the active-power planning model"),
        ("L_crit_{tau,s}", "Parameter", "Critical load served during outage scenario s", "kW", "Usually a fraction of campus load"),
        ("EV_t", "Parameter", "EV charging load at time t", "kW", "Optional; add only if not already included in L_t"),
        ("p_{pv,obs,t}", "Parameter", "Observed PV real power at time t from Processed.csv", "kW", "Used to derive PV availability factor"),
        ("P_{pv,obs}", "Parameter", "Observed PV installed capacity corresponding to the historical PV series", "kW", "If not provided, the code uses the maximum observed PV output"),
        ("phi_t", "Parameter", "PV availability factor at time t", "p.u.", "0 to 1, derived from observed PV or irradiance"),
        ("p_{batt,obs,t}", "Parameter", "Observed battery real power at time t from ProcessedBatteryStorage.csv", "kW", "Optional historical profile for diagnostics and calibration only; not a decision variable"),
        ("c_t", "Parameter", "Grid electricity price at time t", "$/kWh", "Time-varying TOU price or flat tariff"),
        ("EF_t", "Parameter", "Grid emission factor at time t", "kg CO2/kWh", "Flat or time-varying factor"),
        ("w_s", "Parameter", "Weight assigned to outage scenario s", "-", "Used in aggregate reliability metric"),
        ("P_contract", "Parameter", "Grid import contract limit", "kW", "Constraint in grid-connected mode"),
        ("eta_ch", "Parameter", "Battery charging efficiency", "-", "0 to 1"),
        ("eta_dis", "Parameter", "Battery discharging efficiency", "-", "0 to 1"),
        ("SOC_min", "Parameter", "Minimum allowable battery state of charge ratio", "-", "0 to 1"),
        ("SOC_max", "Parameter", "Maximum allowable battery state of charge ratio", "-", "0 to 1"),
        ("r", "Parameter", "Discount rate", "-", "Used in capital recovery factor"),
        ("n_pv", "Parameter", "PV project life", "year", "Economic life of PV"),
        ("n_b", "Parameter", "Battery project life", "year", "Economic life of battery"),
        ("CAPEX_pv", "Parameter", "PV capital cost", "$/kW", "Installed cost"),
        ("FOM_pv", "Parameter", "Annual PV fixed O&M cost", "$/(kW*year)", "Annualized fixed O&M"),
        ("CAPEX_b_E", "Parameter", "Battery energy capital cost", "$/kWh", "Energy component"),
        ("CAPEX_b_P", "Parameter", "Battery power capital cost", "$/kW", "Power component"),
        ("FOM_b_E", "Parameter", "Annual battery energy O&M cost", "$/(kWh*year)", "Annualized fixed O&M"),
        ("FOM_b_P", "Parameter", "Annual battery power O&M cost", "$/(kW*year)", "Annualized fixed O&M"),
        ("X_pv", "Decision variable", "Installed PV capacity", "kW", "Planning variable optimized by the selected outer algorithm"),
        ("E_b", "Decision variable", "Installed battery energy capacity", "kWh", "Planning variable optimized by the selected outer algorithm"),
        ("P_b", "Decision variable", "Installed battery power capacity", "kW", "Planning variable optimized by the selected outer algorithm"),
        ("g_t", "Operational variable", "Grid import power at time t", "kW", "Grid-connected mode only"),
        ("p_{pv,t}", "Operational variable", "Actual PV output used at time t", "kW", "After curtailment if any"),
        ("ch_t", "Operational variable", "Battery charging power at time t", "kW", "Grid-connected mode"),
        ("dis_t", "Operational variable", "Battery discharging power at time t", "kW", "Grid-connected mode"),
        ("soc_t", "Operational variable", "Battery state of charge at time t", "kWh", "Grid-connected mode"),
        ("cur_t", "Operational variable", "Curtailed PV power at time t", "kW", "Grid-connected mode"),
        ("ch_{tau,s}", "Operational variable", "Battery charging power during outage scenario s", "kW", "Islanded mode"),
        ("dis_{tau,s}", "Operational variable", "Battery discharging power during outage scenario s", "kW", "Islanded mode"),
        ("soc_{tau,s}", "Operational variable", "Battery state of charge during outage scenario s", "kWh", "Islanded mode"),
        ("cur_{tau,s}", "Operational variable", "Curtailed PV power during outage scenario s", "kW", "Islanded mode"),
        ("ls_{tau,s}", "Operational variable", "Unserved load during outage scenario s", "kW", "Islanded mode"),
        ("C_pv_ann", "Derived term", "Annualized PV cost", "$/year", "Uses capital recovery factor plus fixed O&M"),
        ("C_bess_ann", "Derived term", "Annualized battery cost", "$/year", "Uses capital recovery factor plus fixed O&M"),
        ("f1", "Objective", "Annualized total economic cost", "$/year", "Minimize"),
        ("f2", "Objective", "Annual grid CO2 emissions", "kg CO2/year", "Minimize"),
        ("f3", "Objective", "Total grid energy imported, sum_t P_grid_import,t * Delta t", "kWh", "Minimize"),
        ("E_grid_imp", "Derived metric", "Total imported grid energy, sum_t g_t * Delta t", "kWh", "This is the third objective f3"),
        ("LPSP_s", "Derived metric", "Loss of power supply probability in outage scenario s", "-", "Unserved energy divided by critical-load energy; retained as a reliability diagnostic, not as f3"),
        ("P_{batt,obs}^{max}", "Derived term", "Maximum absolute observed battery power from the historical battery CSV", "kW", "Diagnostic quantity; can guide search bounds if desired"),
    ]
    return pd.DataFrame(rows, columns=["Symbol", "Category", "Definition", "Unit", "Notes"])


# ---------------------------------------------------------------------------
# Synthetic data generation and data loading
# ---------------------------------------------------------------------------

def infer_time_step_hours(index: pd.DatetimeIndex) -> float:
    if len(index) < 2:
        raise ValueError("Need at least two timestamps to infer time step.")
    diffs = np.diff(index.view("int64")) / 1e9 / 3600.0
    dt = float(pd.Series(diffs).mode().iloc[0])
    if dt <= 0:
        raise ValueError("Non-positive time step detected.")
    return dt


def make_default_price_series(index: pd.DatetimeIndex,
                              offpeak: float = 0.12,
                              midpeak: float = 0.18,
                              onpeak: float = 0.28) -> np.ndarray:
    prices = np.full(len(index), offpeak, dtype=float)
    hours = index.hour
    weekdays = index.dayofweek < 5
    mid_mask = weekdays & (((hours >= 8) & (hours < 16)) | ((hours >= 21) & (hours < 23)))
    on_mask = weekdays & ((hours >= 16) & (hours < 21))
    prices[mid_mask] = midpeak
    prices[on_mask] = onpeak
    return prices


def make_default_emission_series(index: pd.DatetimeIndex,
                                 base: float = 0.42,
                                 peak_add: float = 0.08) -> np.ndarray:
    ef = np.full(len(index), base, dtype=float)
    hours = index.hour
    peak_mask = (hours >= 17) & (hours < 22)
    ef[peak_mask] = base + peak_add
    return ef


def generate_synthetic_data(year: int = 2024,
                            freq: str = "1h",
                            seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.date_range(f"{year}-01-01 00:00:00", f"{year}-12-31 23:00:00", freq=freq)
    if len(index) == 0:
        raise ValueError("Synthetic index is empty.")

    dt_hours = infer_time_step_hours(index)
    doy = index.dayofyear.to_numpy()
    hour = index.hour.to_numpy()
    dow = index.dayofweek.to_numpy()

    seasonal = 1.0 + 0.12 * np.cos(2.0 * np.pi * (doy - 200) / 365.0)
    daily = 0.72 + 0.18 * np.sin(2.0 * np.pi * (hour - 7) / 24.0) + 0.12 * np.sin(4.0 * np.pi * (hour - 7) / 24.0)
    weekday = np.where(dow < 5, 1.0, 0.92)
    noise = rng.normal(0.0, 25.0, size=len(index))
    load_kw = 900.0 * seasonal * daily * weekday + 250.0 + noise
    load_kw = np.clip(load_kw, 250.0, None)

    daylight = np.clip(np.sin(np.pi * (hour - 6) / 12.0), 0.0, None)
    season_solar = 0.75 + 0.25 * np.sin(2.0 * np.pi * (doy - 80) / 365.0)
    cloud = 0.92 - 0.18 * rng.random(len(index))
    pv_availability_pu = np.clip(daylight * season_solar * cloud, 0.0, 1.0)

    df = pd.DataFrame(index=index)
    df["load_kw"] = load_kw.astype(float)
    df["pv_availability_pu"] = pv_availability_pu.astype(float)
    df["price_per_kwh"] = make_default_price_series(index)
    df["ef_grid_kg_per_kwh"] = make_default_emission_series(index)
    df["ev_kw"] = 0.0
    df["critical_load_ratio"] = 0.40
    df["dt_hours"] = dt_hours
    return df


def _resolve_datetime_column(df: pd.DataFrame, preferred: str = "DateTime") -> str:
    if preferred in df.columns:
        return preferred
    preferred_lower = preferred.lower()
    for col in df.columns:
        if str(col).lower() == preferred_lower:
            return col
    for candidate in ["DateTime", "datetime", "Timestamp", "timestamp", "Time", "time", "Date", "date"]:
        if candidate in df.columns:
            return candidate
    return df.columns[0]


def _pick_numeric_value_column(df: pd.DataFrame,
                               preferred: Optional[str] = "RealPower",
                               exclude: Optional[List[str]] = None) -> str:
    exclude = set(exclude or [])

    candidate_order: List[str] = []
    if preferred is not None:
        candidate_order.append(preferred)
    candidate_order.extend([
        "RealPower", "realpower", "Real_Power", "Power", "power",
        "kW", "KW", "value", "Value"
    ])

    for col in candidate_order:
        if col in df.columns and col not in exclude:
            series = pd.to_numeric(df[col], errors="coerce")
            if series.notna().any():
                return col

    good_numeric_cols: List[str] = []
    for col in df.columns:
        if col in exclude:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        if series.notna().sum() >= max(1, int(0.5 * len(series))):
            good_numeric_cols.append(col)

    if good_numeric_cols:
        return good_numeric_cols[0]

    for col in df.columns:
        if col in exclude:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        if series.notna().any():
            return col

    raise ValueError(
        f"Could not infer a numeric value column. Available columns: {list(df.columns)}"
    )


def _read_and_standardize_csv(file_path: str,
                              datetime_col: str = "DateTime",
                              value_col: Optional[str] = "RealPower",
                              new_col: str = "value_kw",
                              extra_cols: Optional[Dict[str, str]] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    raw = pd.read_csv(file_path)

    used_datetime_col = _resolve_datetime_column(raw, datetime_col)
    raw[used_datetime_col] = pd.to_datetime(raw[used_datetime_col], errors="coerce")

    used_value_col = _pick_numeric_value_column(raw, preferred=value_col, exclude=[used_datetime_col])
    out = pd.DataFrame({
        "DateTime": raw[used_datetime_col],
        new_col: pd.to_numeric(raw[used_value_col], errors="coerce"),
    })

    meta: Dict[str, Any] = {
        "file_path": file_path,
        "datetime_col_used": used_datetime_col,
        "value_col_used": used_value_col,
        "n_rows_raw": int(len(raw)),
    }

    if extra_cols:
        for src_col, dest_col in extra_cols.items():
            if src_col in raw.columns:
                out[dest_col] = pd.to_numeric(raw[src_col], errors="coerce")
                meta[f"{dest_col}_source_col"] = src_col

    out = (
        out.dropna(subset=["DateTime"])
           .sort_values("DateTime")
           .drop_duplicates("DateTime")
           .set_index("DateTime")
    )
    meta["n_rows_clean"] = int(len(out))
    return out, meta


def load_real_data(
    load_file: str,
    load_datetime_col: str = "DateTime",
    load_value_col: Optional[str] = "RealPower",
    pv_file: Optional[str] = None,
    pv_datetime_col: str = "DateTime",
    pv_value_col: Optional[str] = "RealPower",
    ev_file: Optional[str] = None,
    ev_datetime_col: str = "DateTime",
    ev_value_col: Optional[str] = "RealPower",
    ev_included_in_load: bool = True,
    price_file: Optional[str] = None,
    price_datetime_col: str = "DateTime",
    price_value_col: Optional[str] = "price_per_kwh",
    ef_file: Optional[str] = None,
    ef_datetime_col: str = "DateTime",
    ef_value_col: Optional[str] = "ef_grid_kg_per_kwh",
    resample_rule: str = "1h",
    observed_pv_capacity_kw: Optional[float] = None,
    fill_method: str = "interpolate",
    battery_file: Optional[str] = None,
    battery_datetime_col: str = "DateTime",
    battery_value_col: Optional[str] = "RealPower",
    include_load_reactive: bool = True,
    load_reactive_col: str = "ReactivePower",
    return_metadata: bool = False,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, Dict[str, Any]]]:
    load_extra = {load_reactive_col: "load_kvar"} if include_load_reactive else None
    load_df, load_meta = _read_and_standardize_csv(
        load_file,
        datetime_col=load_datetime_col,
        value_col=load_value_col,
        new_col="load_kw",
        extra_cols=load_extra,
    )
    frames = [load_df]
    meta: Dict[str, Any] = {
        "loader": "load_real_data",
        "load_file": load_file,
        "load_datetime_col_used": load_meta["datetime_col_used"],
        "load_value_col_used": load_meta["value_col_used"],
        "load_rows_raw": load_meta["n_rows_raw"],
        "load_rows_clean": load_meta["n_rows_clean"],
    }
    if "load_kvar_source_col" in load_meta:
        meta["load_reactive_col_used"] = load_meta["load_kvar_source_col"]

    if pv_file is not None:
        pv_df, pv_meta = _read_and_standardize_csv(
            pv_file,
            datetime_col=pv_datetime_col,
            value_col=pv_value_col,
            new_col="pv_obs_kw",
        )
        frames.append(pv_df)
        meta.update({
            "pv_file": pv_file,
            "pv_datetime_col_used": pv_meta["datetime_col_used"],
            "pv_value_col_used": pv_meta["value_col_used"],
            "pv_rows_raw": pv_meta["n_rows_raw"],
            "pv_rows_clean": pv_meta["n_rows_clean"],
        })

    if battery_file is not None:
        batt_df, batt_meta = _read_and_standardize_csv(
            battery_file,
            datetime_col=battery_datetime_col,
            value_col=battery_value_col,
            new_col="battery_obs_kw",
        )
        frames.append(batt_df)
        meta.update({
            "battery_file": battery_file,
            "battery_datetime_col_used": batt_meta["datetime_col_used"],
            "battery_value_col_used": batt_meta["value_col_used"],
            "battery_rows_raw": batt_meta["n_rows_raw"],
            "battery_rows_clean": batt_meta["n_rows_clean"],
        })

    if ev_file is not None:
        ev_df, ev_meta = _read_and_standardize_csv(
            ev_file,
            datetime_col=ev_datetime_col,
            value_col=ev_value_col,
            new_col="ev_kw",
        )
        frames.append(ev_df)
        meta.update({
            "ev_file": ev_file,
            "ev_datetime_col_used": ev_meta["datetime_col_used"],
            "ev_value_col_used": ev_meta["value_col_used"],
            "ev_rows_raw": ev_meta["n_rows_raw"],
            "ev_rows_clean": ev_meta["n_rows_clean"],
        })

    if price_file is not None:
        price_df, price_meta = _read_and_standardize_csv(
            price_file,
            datetime_col=price_datetime_col,
            value_col=price_value_col,
            new_col="price_per_kwh",
        )
        frames.append(price_df)
        meta.update({
            "price_file": price_file,
            "price_datetime_col_used": price_meta["datetime_col_used"],
            "price_value_col_used": price_meta["value_col_used"],
        })

    if ef_file is not None:
        ef_df, ef_meta = _read_and_standardize_csv(
            ef_file,
            datetime_col=ef_datetime_col,
            value_col=ef_value_col,
            new_col="ef_grid_kg_per_kwh",
        )
        frames.append(ef_df)
        meta.update({
            "ef_file": ef_file,
            "ef_datetime_col_used": ef_meta["datetime_col_used"],
            "ef_value_col_used": ef_meta["value_col_used"],
        })

    df = pd.concat(frames, axis=1)

    if resample_rule is not None:
        df = df.resample(resample_rule).mean()
    meta["resample_rule"] = resample_rule

    if fill_method == "interpolate":
        df = df.interpolate(method="time").ffill().bfill()
    elif fill_method == "ffill":
        df = df.ffill().bfill()
    else:
        df = df.dropna()
    meta["fill_method"] = fill_method

    if "ev_kw" not in df.columns:
        df["ev_kw"] = 0.0

    if not ev_included_in_load:
        df["load_kw"] = df["load_kw"] + df["ev_kw"]

    if "pv_obs_kw" not in df.columns:
        df["pv_obs_kw"] = 0.0

    df["pv_obs_kw"] = df["pv_obs_kw"].clip(lower=0.0)

    if observed_pv_capacity_kw is None:
        observed_pv_capacity_kw = max(float(df["pv_obs_kw"].max()), 1.0)

    df["pv_availability_pu"] = (df["pv_obs_kw"] / observed_pv_capacity_kw).clip(lower=0.0, upper=1.0)

    if "battery_obs_kw" not in df.columns:
        df["battery_obs_kw"] = 0.0

    df["battery_obs_abs_kw"] = df["battery_obs_kw"].abs()

    if "price_per_kwh" not in df.columns:
        df["price_per_kwh"] = make_default_price_series(df.index)

    if "ef_grid_kg_per_kwh" not in df.columns:
        df["ef_grid_kg_per_kwh"] = make_default_emission_series(df.index)

    if "load_kvar" not in df.columns:
        df["load_kvar"] = np.nan

    df["critical_load_ratio"] = 0.40
    df["dt_hours"] = infer_time_step_hours(df.index)

    meta.update({
        "n_rows_final": int(len(df)),
        "start_time": str(df.index.min()),
        "end_time": str(df.index.max()),
        "dt_hours": float(df["dt_hours"].iloc[0]),
        "observed_pv_capacity_kw_used": float(observed_pv_capacity_kw),
        "observed_battery_power_max_kw": float(df["battery_obs_abs_kw"].max()),
        "load_peak_kw": float(df["load_kw"].max()),
        "load_mean_kw": float(df["load_kw"].mean()),
        "pv_peak_obs_kw": float(df["pv_obs_kw"].max()),
    })

    df.attrs["input_metadata"] = meta
    if return_metadata:
        return df, meta
    return df


def load_preprocessed_script_outputs(
    load_file: str = "/content/ProcessedData.csv",
    pv_file: Optional[str] = "/content/Processed.csv",
    battery_file: Optional[str] = "/content/ProcessedBatteryStorage.csv",
    ev_file: Optional[str] = None,
    price_file: Optional[str] = None,
    ef_file: Optional[str] = None,
    ev_included_in_load: bool = True,
    observed_pv_capacity_kw: Optional[float] = None,
    resample_rule: str = "1h",
    fill_method: str = "interpolate",
    return_metadata: bool = False,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, Dict[str, Any]]]:
    """
    Convenience wrapper for the three preprocessing-script outputs:
        ProcessedData.csv             from PythonBuildingLoad.py
        Processed.csv                 from PythonPVGenerator.py
        ProcessedBatteryStorage.csv   from PythonBatteryStorage.py

    Expected default schema
    -----------------------
    ProcessedData.csv
        DateTime, RealPower[, ReactivePower]

    Processed.csv
        DateTime, RealPower

    ProcessedBatteryStorage.csv
        DateTime, <battery power column>
        The battery power column is auto-detected if it is not literally named RealPower.
    """
    return load_real_data(
        load_file=load_file,
        load_datetime_col="DateTime",
        load_value_col="RealPower",
        pv_file=pv_file,
        pv_datetime_col="DateTime",
        pv_value_col="RealPower",
        battery_file=battery_file,
        battery_datetime_col="DateTime",
        battery_value_col="RealPower",
        ev_file=ev_file,
        ev_datetime_col="DateTime",
        ev_value_col="RealPower",
        ev_included_in_load=ev_included_in_load,
        price_file=price_file,
        price_datetime_col="DateTime",
        price_value_col="price_per_kwh",
        ef_file=ef_file,
        ef_datetime_col="DateTime",
        ef_value_col="ef_grid_kg_per_kwh",
        resample_rule=resample_rule,
        observed_pv_capacity_kw=observed_pv_capacity_kw,
        fill_method=fill_method,
        include_load_reactive=True,
        load_reactive_col="ReactivePower",
        return_metadata=return_metadata,
    )



# ---------------------------------------------------------------------------
# Raw folder preprocessing for the uploaded "Data Files" structure
# ---------------------------------------------------------------------------

DEFAULT_BUILDING_CALIBRATION: Dict[str, Tuple[float, float]] = {
    "RobinsonHall.csv": (0.4, 0.4),
    "CenterHall.csv": (0.5, 1.0),
    "EastCampus.csv": (1.0, 1.0),
    "GalbraithHall.csv": (0.5, 0.5),
    "GeiselLibrary.csv": (0.3, 1.0),
    "HopkinsBuilding.csv": (0.35, 0.5),
    "OttersonHall.csv": (0.35, 0.5),
    "Mandeville.csv": (0.75, 1.0),
    "PepperCanyon.csv": (0.7, 1.0),
    "PoliceBuilding.csv": (0.4, 0.7),
    "RadyHall.csv": (0.7, 1.0),
    "SocialScience.csv": (0.7, 1.0),
    "StudentServices.csv": (0.5, 1.0),
    "MusicBuilding.csv": (0.6, 1.0),
    "TradeStreetTotal.csv": (3.5, 1.0),
}

DEFAULT_BATTERY_RATING_KW: Dict[str, float] = {
    "BatteryStorage.csv": 1800.0,
    "TradeStreetBattery.csv": 200.0,
}


def list_available_raw_files(data_root: str) -> Dict[str, List[str]]:
    """
    List available CSV files under the uploaded "Data Files" folder.
    """
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"Data root not found: {data_root}")

    buckets = {
        "building_load": [],
        "building_load_with_ev": [],
        "pv_generator": [],
        "trade_street": [],
        "top_level_csv": [],
    }
    for path in sorted(root.rglob("*.csv")):
        rel = str(path.relative_to(root))
        if rel.startswith("BuildingLoad/"):
            buckets["building_load"].append(rel)
        elif rel.startswith("BuildingLoadWithEV/"):
            buckets["building_load_with_ev"].append(rel)
        elif rel.startswith("PVGenerator/"):
            buckets["pv_generator"].append(rel)
        elif rel.startswith("Trade Street Off-campus Microgrid/"):
            buckets["trade_street"].append(rel)
        else:
            buckets["top_level_csv"].append(rel)
    return buckets


def _parse_and_sort_power_csv(file_path: str,
                              datetime_col: str = "DateTime") -> pd.DataFrame:
    df = pd.read_csv(file_path)
    if datetime_col not in df.columns:
        datetime_col = _resolve_datetime_column(df, preferred=datetime_col)
    df[datetime_col] = pd.to_datetime(df[datetime_col], errors="coerce")
    df = df.dropna(subset=[datetime_col]).copy()
    df = df.sort_values(datetime_col).drop_duplicates(subset=[datetime_col], keep="last")
    return df.reset_index(drop=True)


def _reindex_regular(df: pd.DataFrame,
                     freq: str = "15min",
                     datetime_col: str = "DateTime") -> pd.DataFrame:
    df = df.copy()
    df[datetime_col] = pd.to_datetime(df[datetime_col], errors="coerce")
    df = df.dropna(subset=[datetime_col]).sort_values(datetime_col)
    start = df[datetime_col].min()
    end = df[datetime_col].max()
    full_index = pd.date_range(start, end, freq=freq)
    out = df.set_index(datetime_col).reindex(full_index)
    out.index.name = "DateTime"
    return out.reset_index()


def _fill_missing_from_previous_day(series: pd.Series,
                                    steps_per_day: int = 96) -> pd.Series:
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    for i in range(len(arr)):
        if np.isnan(arr[i]):
            if i >= steps_per_day and not np.isnan(arr[i - steps_per_day]):
                arr[i] = arr[i - steps_per_day]
            elif i > 0 and not np.isnan(arr[i - 1]):
                arr[i] = arr[i - 1]
    s = pd.Series(arr).ffill().bfill()
    return s


def _replace_flagged_with_previous_day(arr: np.ndarray,
                                       flags: np.ndarray,
                                       steps_per_day: int = 96) -> np.ndarray:
    out = arr.copy()
    idxs = np.where(flags)[0]
    for i in idxs:
        if i >= steps_per_day and not np.isnan(out[i - steps_per_day]):
            out[i] = out[i - steps_per_day]
        elif i > 0 and not np.isnan(out[i - 1]):
            out[i] = out[i - 1]
    out = pd.Series(out).ffill().bfill().to_numpy(dtype=float)
    return out


def preprocess_building_load_csv(file_path: str,
                                 cal_real: Optional[float] = None,
                                 cal_reactive: Optional[float] = None,
                                 freq: str = "15min") -> pd.DataFrame:
    """
    Approximate the cleaning logic used in PythonBuildingLoad.py, but without
    requiring manual uncommenting inside the original script.
    """
    basename = Path(file_path).name
    default_real, default_reactive = DEFAULT_BUILDING_CALIBRATION.get(basename, (0.7, 1.0))
    cal_real = default_real if cal_real is None else float(cal_real)
    cal_reactive = default_reactive if cal_reactive is None else float(cal_reactive)

    raw = _parse_and_sort_power_csv(file_path, datetime_col="DateTime")
    cols = [c for c in raw.columns if c != "DateTime"]
    if "RealPower" not in cols:
        real_col = _pick_numeric_value_column(raw, preferred="RealPower", exclude=["DateTime"])
    else:
        real_col = "RealPower"

    reactive_col = "ReactivePower" if "ReactivePower" in raw.columns else None

    df = raw[["DateTime", real_col] + ([reactive_col] if reactive_col else [])].copy()
    df = df.rename(columns={real_col: "RealPower"})
    if reactive_col:
        df = df.rename(columns={reactive_col: "ReactivePower"})

    df = _reindex_regular(df, freq=freq, datetime_col="DateTime")
    df["RealPower"] = _fill_missing_from_previous_day(df["RealPower"], steps_per_day=int(pd.Timedelta("1D") / pd.Timedelta(freq)))
    if "ReactivePower" in df.columns:
        df["ReactivePower"] = _fill_missing_from_previous_day(df["ReactivePower"], steps_per_day=int(pd.Timedelta("1D") / pd.Timedelta(freq)))

    steps_per_day = int(pd.Timedelta("1D") / pd.Timedelta(freq))

    real = pd.to_numeric(df["RealPower"], errors="coerce").ffill().bfill().to_numpy(dtype=float)
    smooth_real = gaussian_filter1d(real, sigma=2)
    avg_real = pd.Series(np.abs(real)).rolling(steps_per_day * 7, min_periods=1).mean().to_numpy(dtype=float)
    avg_real = np.where(avg_real < 1e-6, np.nanmean(avg_real[np.isfinite(avg_real)]) if np.isfinite(avg_real).any() else 1.0, avg_real)
    flags_real = np.abs(real - smooth_real) > cal_real * avg_real
    df["RealPower"] = _replace_flagged_with_previous_day(real, flags_real, steps_per_day=steps_per_day)

    if "ReactivePower" in df.columns:
        reactive = pd.to_numeric(df["ReactivePower"], errors="coerce").ffill().bfill().to_numpy(dtype=float)
        smooth_reactive = gaussian_filter1d(reactive, sigma=2)
        avg_reactive = pd.Series(np.abs(reactive)).rolling(steps_per_day * 7, min_periods=1).mean().to_numpy(dtype=float)
        avg_reactive = np.where(avg_reactive < 10.0, 10.0, avg_reactive)
        flags_reactive = np.abs(reactive - smooth_reactive) > cal_reactive * avg_reactive
        df["ReactivePower"] = _replace_flagged_with_previous_day(reactive, flags_reactive, steps_per_day=steps_per_day)

    return df


def preprocess_pv_csv(file_path: str,
                      freq: str = "15min") -> pd.DataFrame:
    """
    Approximate the cleaning logic used in PythonPVGenerator.py.
    """
    raw = _parse_and_sort_power_csv(file_path, datetime_col="DateTime")
    value_col = _pick_numeric_value_column(raw, preferred="RealPower", exclude=["DateTime"])
    df = raw[["DateTime", value_col]].copy().rename(columns={value_col: "RealPower"})

    df = _reindex_regular(df, freq=freq, datetime_col="DateTime")
    df["RealPower"] = pd.to_numeric(df["RealPower"], errors="coerce").fillna(0.0)

    arr = df["RealPower"].to_numpy(dtype=float)
    smooth = gaussian_filter1d(arr, sigma=1)
    pmax = float(np.nanmax(smooth)) if len(smooth) > 0 else 0.0
    steps_per_day = int(pd.Timedelta("1D") / pd.Timedelta(freq))
    hours = pd.to_datetime(df["DateTime"]).dt.hour.to_numpy()
    night_mask = np.isin(hours, [21, 22, 23, 0, 1, 2, 3, 4])
    flags = (arr < -3.0) | (arr > 1.1 * max(pmax, 1.0)) | ((arr > 1.0) & night_mask)
    cleaned = _replace_flagged_with_previous_day(arr, flags, steps_per_day=steps_per_day)

    for end in range(steps_per_day, len(cleaned) + 1, steps_per_day):
        start = end - steps_per_day
        if np.nanmax(cleaned[start:end]) <= 0.1 and start >= steps_per_day:
            cleaned[start:end] = cleaned[start - steps_per_day:start]

    cleaned = np.clip(cleaned, 0.0, None)
    df["RealPower"] = cleaned
    return df


def preprocess_battery_csv(file_path: str,
                           rating_kw: Optional[float] = None,
                           freq: str = "15min") -> pd.DataFrame:
    """
    Approximate the cleaning logic used in PythonBatteryStorage.py.
    """
    basename = Path(file_path).name
    rating_kw = DEFAULT_BATTERY_RATING_KW.get(basename, 1000.0) if rating_kw is None else float(rating_kw)

    raw = _parse_and_sort_power_csv(file_path, datetime_col="DateTime")
    value_col = _pick_numeric_value_column(raw, preferred="RealPower", exclude=["DateTime"])
    df = raw[["DateTime", value_col]].copy().rename(columns={value_col: "RealPower"})

    df = _reindex_regular(df, freq=freq, datetime_col="DateTime")
    steps_per_day = int(pd.Timedelta("1D") / pd.Timedelta(freq))
    df["RealPower"] = _fill_missing_from_previous_day(df["RealPower"], steps_per_day=steps_per_day)

    arr = pd.to_numeric(df["RealPower"], errors="coerce").ffill().bfill().to_numpy(dtype=float)
    flags = np.abs(arr) > rating_kw
    df["RealPower"] = _replace_flagged_with_previous_day(arr, flags, steps_per_day=steps_per_day)
    return df


def chargepoint_sessions_to_power_csv(file_path: str,
                                      station_filters: Optional[List[str]] = None,
                                      freq: str = "15min") -> pd.DataFrame:
    """
    Convert ChargePoint session records into a regular EV power time series.

    Energy is spread uniformly across the active charging window of each session.
    The output schema matches the other preprocessed CSVs:
        DateTime, RealPower
    """
    raw = pd.read_csv(file_path)
    if "Start Date" not in raw.columns or "End Date" not in raw.columns or "Energy (kWh)" not in raw.columns:
        raise ValueError("ChargePointEV.csv must include Start Date, End Date, and Energy (kWh).")

    if station_filters:
        mask = np.zeros(len(raw), dtype=bool)
        station_series = raw["Station Name"].astype(str)
        for token in station_filters:
            mask |= station_series.str.contains(str(token), case=False, na=False)
        raw = raw.loc[mask].copy()

    raw["start_dt"] = pd.to_datetime(raw["Start Date"], errors="coerce")
    raw["end_dt"] = pd.to_datetime(raw["End Date"], errors="coerce")
    raw["energy_kwh"] = pd.to_numeric(raw["Energy (kWh)"], errors="coerce")
    raw = raw.dropna(subset=["start_dt", "end_dt", "energy_kwh"]).copy()
    raw = raw[raw["end_dt"] > raw["start_dt"]].copy()
    if raw.empty:
        return pd.DataFrame(columns=["DateTime", "RealPower"])

    start = raw["start_dt"].min().floor(freq)
    end = raw["end_dt"].max().ceil(freq)
    index = pd.date_range(start, end, freq=freq)
    power = np.zeros(len(index), dtype=float)
    dt_hours = pd.Timedelta(freq).total_seconds() / 3600.0

    index_ns = index.view("int64")
    for _, row in raw.iterrows():
        s = pd.Timestamp(row["start_dt"])
        e = pd.Timestamp(row["end_dt"])
        duration_h = (e - s).total_seconds() / 3600.0
        if duration_h <= 0:
            continue
        avg_power = float(row["energy_kwh"]) / duration_h
        left = max(0, int(np.searchsorted(index_ns, s.value, side="right") - 1))
        right = min(len(index) - 1, int(np.searchsorted(index_ns, e.value, side="left")))
        for i in range(left, right + 1):
            bin_start = index[i]
            bin_end = bin_start + pd.Timedelta(freq)
            overlap_h = max(0.0, (min(e, bin_end) - max(s, bin_start)).total_seconds() / 3600.0)
            if overlap_h > 0:
                power[i] += avg_power * overlap_h / dt_hours

    df = pd.DataFrame({"DateTime": index, "RealPower": power})
    return df


def _aggregate_regular_power_frames(frames: List[pd.DataFrame],
                                    value_columns: List[str],
                                    alignment: str = "intersection") -> pd.DataFrame:
    if not frames:
        raise ValueError("No dataframes supplied for aggregation.")
    dfs = []
    for df in frames:
        tmp = df.copy()
        tmp["DateTime"] = pd.to_datetime(tmp["DateTime"], errors="coerce")
        tmp = tmp.dropna(subset=["DateTime"]).sort_values("DateTime")
        tmp = tmp.set_index("DateTime")
        dfs.append(tmp)

    if alignment not in {"intersection", "union"}:
        raise ValueError("alignment must be 'intersection' or 'union'.")

    if alignment == "intersection":
        start = max(df.index.min() for df in dfs)
        end = min(df.index.max() for df in dfs)
    else:
        start = min(df.index.min() for df in dfs)
        end = max(df.index.max() for df in dfs)

    if end < start:
        raise ValueError("Selected files have no overlapping time range.")

    freq = pd.infer_freq(dfs[0].index[:8])
    if freq is None:
        diffs = pd.Series(np.diff(dfs[0].index.view("int64"))).mode()
        step_ns = int(diffs.iloc[0]) if not diffs.empty else int(pd.Timedelta("15min").value)
        freq = pd.to_timedelta(step_ns, unit="ns")
    common_index = pd.date_range(start, end, freq=freq)

    out = pd.DataFrame(index=common_index)
    for col in value_columns:
        out[col] = 0.0

    for df in dfs:
        tmp = df.reindex(common_index)
        for col in value_columns:
            if col in tmp.columns:
                out[col] = out[col] + pd.to_numeric(tmp[col], errors="coerce").fillna(0.0)

    out = out.reset_index().rename(columns={"index": "DateTime"})
    return out


def prepare_processed_case_from_raw_folder(
    data_root: str,
    load_files: List[str],
    pv_files: Optional[List[str]] = None,
    battery_file: Optional[str] = None,
    ev_file: Optional[str] = None,
    chargepoint_ev_file: Optional[str] = None,
    chargepoint_station_filters: Optional[List[str]] = None,
    ev_included_in_load: bool = True,
    output_dir: str = "/content/preprocessed_case",
    study_start: Optional[str] = None,
    study_end: Optional[str] = None,
    alignment: str = "intersection",
    raw_freq: str = "15min",
) -> Dict[str, Any]:
    """
    Read the uploaded "Data Files" folder structure, preprocess the selected raw
    CSV files, write ProcessedData.csv, Processed.csv, and
    ProcessedBatteryStorage.csv, and return their paths.

    The generated files deliberately match the column names used by the original
    three preprocessing scripts:
        ProcessedData.csv             DateTime, RealPower[, ReactivePower]
        Processed.csv                 DateTime, RealPower
        ProcessedBatteryStorage.csv   DateTime, RealPower
    """
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"Data root not found: {data_root}")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    processed_loads = []
    load_meta = []
    for rel in load_files:
        path = root / rel
        df = preprocess_building_load_csv(str(path), freq=raw_freq)
        processed_loads.append(df)
        load_meta.append({"file": rel, "rows": int(len(df))})

    if not processed_loads:
        raise ValueError("At least one load file must be selected.")

    load_has_reactive = any("ReactivePower" in df.columns for df in processed_loads)
    load_value_cols = ["RealPower"] + (["ReactivePower"] if load_has_reactive else [])
    load_agg = _aggregate_regular_power_frames(processed_loads, value_columns=load_value_cols, alignment=alignment)

    processed_pv = []
    pv_meta = []
    for rel in (pv_files or []):
        path = root / rel
        df = preprocess_pv_csv(str(path), freq=raw_freq)
        processed_pv.append(df)
        pv_meta.append({"file": rel, "rows": int(len(df))})

    pv_agg = None
    if processed_pv:
        pv_agg = _aggregate_regular_power_frames(processed_pv, value_columns=["RealPower"], alignment=alignment)

    battery_df = None
    if battery_file:
        battery_df = preprocess_battery_csv(str(root / battery_file), freq=raw_freq)

    ev_df = None
    if chargepoint_ev_file:
        ev_df = chargepoint_sessions_to_power_csv(
            str(root / chargepoint_ev_file),
            station_filters=chargepoint_station_filters,
            freq=raw_freq,
        )
    elif ev_file:
        ev_df = preprocess_building_load_csv(str(root / ev_file), freq=raw_freq)[["DateTime", "RealPower"]].copy()

    # Determine common study window across the primary modeled streams.
    primary_frames = [load_agg]
    if pv_agg is not None:
        primary_frames.append(pv_agg)
    if ev_df is not None and not ev_included_in_load:
        primary_frames.append(ev_df)

    common_start = max(pd.to_datetime(df["DateTime"]).min() for df in primary_frames)
    common_end = min(pd.to_datetime(df["DateTime"]).max() for df in primary_frames)

    if study_start is not None:
        common_start = max(common_start, pd.to_datetime(study_start))
    if study_end is not None:
        common_end = min(common_end, pd.to_datetime(study_end))

    if common_end < common_start:
        raise ValueError("The chosen study period does not overlap the selected files.")

    def _slice(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
        if df is None:
            return None
        out = df.copy()
        out["DateTime"] = pd.to_datetime(out["DateTime"], errors="coerce")
        out = out[(out["DateTime"] >= common_start) & (out["DateTime"] <= common_end)].copy()
        out = out.sort_values("DateTime").reset_index(drop=True)
        return out

    load_agg = _slice(load_agg)
    pv_agg = _slice(pv_agg)
    battery_df = _slice(battery_df)
    ev_df = _slice(ev_df)

    if ev_df is not None and ev_included_in_load:
        load_agg = load_agg.merge(ev_df, on="DateTime", how="left", suffixes=("", "_EV"))
        load_agg["RealPower_EV"] = pd.to_numeric(load_agg["RealPower_EV"], errors="coerce").fillna(0.0)
        load_agg["RealPower"] = pd.to_numeric(load_agg["RealPower"], errors="coerce").fillna(0.0) + load_agg["RealPower_EV"]
        load_agg = load_agg.drop(columns=["RealPower_EV"])

    load_out = output_path / "ProcessedData.csv"
    pv_out = output_path / "Processed.csv"
    batt_out = output_path / "ProcessedBatteryStorage.csv"
    ev_out = output_path / "ProcessedEV.csv"

    load_agg.to_csv(load_out, index=False)
    if pv_agg is not None:
        pv_agg.to_csv(pv_out, index=False)
    else:
        pd.DataFrame({"DateTime": load_agg["DateTime"], "RealPower": 0.0}).to_csv(pv_out, index=False)
    if battery_df is not None:
        battery_df.to_csv(batt_out, index=False)
    else:
        pd.DataFrame({"DateTime": load_agg["DateTime"], "RealPower": 0.0}).to_csv(batt_out, index=False)
    if ev_df is not None and not ev_included_in_load:
        ev_df.to_csv(ev_out, index=False)

    metadata = {
        "data_root": str(root),
        "output_dir": str(output_path),
        "load_files": load_files,
        "pv_files": pv_files or [],
        "battery_file": battery_file,
        "ev_file": ev_file,
        "chargepoint_ev_file": chargepoint_ev_file,
        "chargepoint_station_filters": chargepoint_station_filters,
        "ev_included_in_load": bool(ev_included_in_load),
        "study_start": str(common_start),
        "study_end": str(common_end),
        "load_rows": int(len(load_agg)),
        "pv_rows": int(len(pv_agg)) if pv_agg is not None else int(len(load_agg)),
        "battery_rows": int(len(battery_df)) if battery_df is not None else 0,
        "ev_rows": int(len(ev_df)) if ev_df is not None else 0,
        "processed_load_file": str(load_out),
        "processed_pv_file": str(pv_out),
        "processed_battery_file": str(batt_out),
        "processed_ev_file": str(ev_out) if (ev_df is not None and not ev_included_in_load) else None,
        "load_component_metadata": load_meta,
        "pv_component_metadata": pv_meta,
    }
    return metadata


def load_case_from_raw_folder(
    data_root: str,
    load_files: List[str],
    pv_files: Optional[List[str]] = None,
    battery_file: Optional[str] = None,
    ev_file: Optional[str] = None,
    chargepoint_ev_file: Optional[str] = None,
    chargepoint_station_filters: Optional[List[str]] = None,
    ev_included_in_load: bool = True,
    output_dir: str = "/content/preprocessed_case",
    study_start: Optional[str] = None,
    study_end: Optional[str] = None,
    alignment: str = "intersection",
    raw_freq: str = "15min",
    observed_pv_capacity_kw: Optional[float] = None,
    resample_rule: str = "1h",
    fill_method: str = "interpolate",
    return_metadata: bool = False,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, Dict[str, Any]]]:
    """
    End-to-end helper:
    raw folder -> processed CSVs -> model-ready dataframe
    """
    meta = prepare_processed_case_from_raw_folder(
        data_root=data_root,
        load_files=load_files,
        pv_files=pv_files,
        battery_file=battery_file,
        ev_file=ev_file,
        chargepoint_ev_file=chargepoint_ev_file,
        chargepoint_station_filters=chargepoint_station_filters,
        ev_included_in_load=ev_included_in_load,
        output_dir=output_dir,
        study_start=study_start,
        study_end=study_end,
        alignment=alignment,
        raw_freq=raw_freq,
    )

    df, model_meta = load_preprocessed_script_outputs(
        load_file=meta["processed_load_file"],
        pv_file=meta["processed_pv_file"],
        battery_file=meta["processed_battery_file"],
        ev_file=meta["processed_ev_file"],
        ev_included_in_load=ev_included_in_load,
        observed_pv_capacity_kw=observed_pv_capacity_kw,
        resample_rule=resample_rule,
        fill_method=fill_method,
        return_metadata=True,
    )
    combined_meta = {"raw_folder": meta, "model_input": model_meta}
    if return_metadata:
        return df, combined_meta
    return df


def example_raw_folder_config(data_root: str = "/content/Data Files") -> Dict[str, Any]:
    """
    Return example configurations for the exact folder structure found inside
    the uploaded ZIP.
    """
    return {
        "campus_subset": {
            "data_root": data_root,
            "load_files": [
                "BuildingLoad/CenterHall.csv",
                "BuildingLoad/RadyHall.csv",
                "BuildingLoad/StudentServices.csv",
            ],
            "pv_files": [
                "PVGenerator/BioEngineeringPV.csv",
                "PVGenerator/CUP_PV.csv",
                "PVGenerator/PriceCenterA_PV.csv",
            ],
            "battery_file": "BatteryStorage.csv",
            "ev_file": None,
            "chargepoint_ev_file": None,
            "ev_included_in_load": True,
            "study_start": "2019-03-01 00:00:00",
            "study_end": "2020-02-29 23:45:00",
            "alignment": "intersection",
            "raw_freq": "15min",
            "resample_rule": "1h",
        },
        "hopkins_with_ev": {
            "data_root": data_root,
            "load_files": ["BuildingLoadWithEV/HopkinsBuilding.csv"],
            "pv_files": ["PVGenerator/HopkinsParkingPV.csv"],
            "battery_file": "BatteryStorage.csv",
            "ev_file": "BuildingLoadWithEV/HopkinsEV.csv",
            "chargepoint_ev_file": None,
            "ev_included_in_load": False,
            "study_start": "2019-04-01 00:00:00",
            "study_end": "2019-12-31 23:45:00",
            "alignment": "intersection",
            "raw_freq": "15min",
            "resample_rule": "1h",
        },
        "trade_street": {
            "data_root": data_root,
            "load_files": ["Trade Street Off-campus Microgrid/TradeStreetTotal.csv"],
            "pv_files": ["Trade Street Off-campus Microgrid/TradeStreetPV.csv"],
            "battery_file": "Trade Street Off-campus Microgrid/TradeStreetBattery.csv",
            "ev_file": None,
            "chargepoint_ev_file": None,
            "ev_included_in_load": True,
            "study_start": "2018-01-01 00:00:00",
            "study_end": "2018-09-19 23:45:00",
            "alignment": "intersection",
            "raw_freq": "15min",
            "resample_rule": "1h",
        },
    }

# ---------------------------------------------------------------------------
# ZIP input helpers for Google Colab
# ---------------------------------------------------------------------------


def extract_uploaded_zip(zip_path: str,
                         extract_dir: str = "/content",
                         overwrite: bool = True) -> str:
    """
    Extract an uploaded ZIP file and return the detected data root path.
    This helper is intended for Google Colab workflows.
    """
    zip_file = Path(zip_path)
    if not zip_file.exists():
        raise FileNotFoundError(f"ZIP file not found: {zip_path}")

    extract_base = Path(extract_dir)
    extract_base.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_file, "r") as zf:
        names = [n for n in zf.namelist() if n and not n.startswith("__MACOSX")]
        top_levels = []
        for name in names:
            parts = Path(name).parts
            if parts:
                top = parts[0]
                if top not in top_levels:
                    top_levels.append(top)
        if overwrite:
            for top in top_levels:
                top_path = extract_base / top
                if top_path.exists() and top_path.is_dir():
                    import shutil
                    shutil.rmtree(top_path)
                elif top_path.exists():
                    top_path.unlink()
        zf.extractall(extract_base)

    for top in top_levels:
        candidate = extract_base / top
        if candidate.exists() and candidate.is_dir():
            return str(candidate)

    fallback = extract_base / zip_file.stem
    if fallback.exists() and fallback.is_dir():
        return str(fallback)

    raise FileNotFoundError("Unable to determine extracted data root from the uploaded ZIP file.")


def get_case_configs_from_uploaded_zip(zip_path: str,
                                       extract_dir: str = "/content",
                                       overwrite: bool = True) -> Dict[str, Any]:
    """
    Extract the uploaded ZIP file and return the example case configurations
    mapped to the extracted data root.
    """
    data_root = extract_uploaded_zip(zip_path, extract_dir=extract_dir, overwrite=overwrite)
    cases = example_raw_folder_config(data_root)
    return {
        "data_root": data_root,
        "cases": cases,
        "default_case_name": DEFAULT_BENCHMARK_CASE,
        "default_case_cfg": cases[DEFAULT_BENCHMARK_CASE],
        "algorithms": list(FULL_BENCHMARK_ALGORITHMS),
        "reporting_note": BENCHMARK_REPORTING_NOTE,
    }


# ---------------------------------------------------------------------------
# Default benchmark configuration for the current campus case
# ---------------------------------------------------------------------------

DEFAULT_BENCHMARK_CASE = "campus_subset"
FULL_BENCHMARK_ALGORITHMS = ["MOPWO", "NSGA2", "MOPSO", "MOEAD", "SPEA2", "GDE3"]


def get_default_benchmark_setup(data_root: str = "/content/Data Files") -> Dict[str, Any]:
    """
    Return the default benchmark case configuration and the full algorithm set
    used for transparent reporting.
    """
    cases = example_raw_folder_config(data_root)
    if DEFAULT_BENCHMARK_CASE not in cases:
        raise KeyError(f"Default case {DEFAULT_BENCHMARK_CASE!r} not found in example_raw_folder_config().")
    return {
        "case_name": DEFAULT_BENCHMARK_CASE,
        "case_cfg": cases[DEFAULT_BENCHMARK_CASE],
        "algorithms": list(FULL_BENCHMARK_ALGORITHMS),
        "reporting_note": BENCHMARK_REPORTING_NOTE,
    }



def create_outage_scenarios(df: pd.DataFrame,
                            durations_hours: List[float] = [4.0, 8.0, 24.0],
                            critical_load_ratio: float = 0.40) -> List[Dict[str, Any]]:
    n = len(df)
    dt = float(df["dt_hours"].iloc[0])
    anchors = [0.20, 0.50, 0.80]
    scenarios: List[Dict[str, Any]] = []

    for i, duration_h in enumerate(durations_hours):
        start_idx = int(anchors[min(i, len(anchors) - 1)] * (n - 1))
        n_steps = max(1, int(round(duration_h / dt)))
        start_idx = min(start_idx, max(0, n - n_steps))
        scenarios.append({
            "name": f"scenario_{i+1}_{int(duration_h)}h",
            "start_idx": start_idx,
            "n_steps": n_steps,
            "critical_load_ratio": critical_load_ratio,
            "weight": 1.0,
        })
    total_w = sum(s["weight"] for s in scenarios)
    for s in scenarios:
        s["weight"] /= total_w
    return scenarios


# ---------------------------------------------------------------------------
# Economic helpers
# ---------------------------------------------------------------------------

def capital_recovery_factor(rate: float, years: int) -> float:
    if years <= 0:
        raise ValueError("Project life must be positive.")
    if abs(rate) < 1e-12:
        return 1.0 / years
    return rate * (1.0 + rate) ** years / ((1.0 + rate) ** years - 1.0)


def annualized_pv_cost(x_pv_kw: float, params: Dict[str, float]) -> float:
    crf = capital_recovery_factor(params["discount_rate"], int(params["pv_life_years"]))
    return x_pv_kw * (params["pv_capex_per_kw"] * crf + params["pv_fixed_om_per_kw_year"])


def annualized_bess_cost(e_b_kwh: float, p_b_kw: float, params: Dict[str, float]) -> float:
    crf = capital_recovery_factor(params["discount_rate"], int(params["bess_life_years"]))
    return (
        e_b_kwh * (params["bess_capex_per_kwh"] * crf + params["bess_fixed_om_per_kwh_year"])
        + p_b_kw * (params["bess_power_capex_per_kw"] * crf + params["bess_fixed_om_per_kw_year"])
    )


# ---------------------------------------------------------------------------
# Dispatch simulation
# ---------------------------------------------------------------------------

def dispatch_grid_mode(candidate: Tuple[float, float, float],
                       df: pd.DataFrame,
                       params: Dict[str, float]) -> Dict[str, Any]:
    x_pv_kw, e_b_kwh, p_b_kw = [float(v) for v in candidate]
    n = len(df)
    dt = float(df["dt_hours"].iloc[0])
    load = df["load_kw"].to_numpy(dtype=float)
    phi = df["pv_availability_pu"].to_numpy(dtype=float)
    price = df["price_per_kwh"].to_numpy(dtype=float)
    ef = df["ef_grid_kg_per_kwh"].to_numpy(dtype=float)

    soc_min = params["soc_min"] * e_b_kwh
    soc_max = params["soc_max"] * e_b_kwh
    reserve_soc = min(soc_max, max(soc_min, params["island_reserve_soc_ratio"] * e_b_kwh))
    initial_soc = min(soc_max, max(soc_min, params["initial_soc_ratio"] * e_b_kwh))
    target_soc = min(soc_max, max(reserve_soc, params["target_soc_ratio"] * e_b_kwh))
    eta_ch = params["eta_ch"]
    eta_dis = params["eta_dis"]
    contract_limit = params["contract_limit_kw"]

    g = np.zeros(n, dtype=float)
    pv_used = np.zeros(n, dtype=float)
    ch = np.zeros(n, dtype=float)
    dis = np.zeros(n, dtype=float)
    soc_series = np.zeros(n, dtype=float)
    cur = np.zeros(n, dtype=float)
    contract_violation_kw = np.zeros(n, dtype=float)

    soc = initial_soc
    price_std = float(np.std(price))
    use_price_arbitrage = price_std > 1e-6
    high_price_threshold = np.quantile(price, params["discharge_price_quantile"]) if use_price_arbitrage else np.inf
    low_price_threshold = np.quantile(price, params["grid_charge_price_quantile"]) if use_price_arbitrage else -np.inf

    for t in range(n):
        pv_potential = max(0.0, phi[t] * x_pv_kw)
        pv_to_load = min(load[t], pv_potential)
        remaining_load = load[t] - pv_to_load
        pv_surplus = pv_potential - pv_to_load

        charge_from_pv = 0.0
        if e_b_kwh > 0.0 and p_b_kw > 0.0 and pv_surplus > 0.0:
            charge_headroom = max(0.0, (soc_max - soc) / (eta_ch * dt))
            charge_from_pv = min(pv_surplus, p_b_kw, charge_headroom)
            soc += charge_from_pv * eta_ch * dt
            pv_surplus -= charge_from_pv

        need_peak_shave = remaining_load > contract_limit
        high_price = price[t] >= high_price_threshold
        can_discharge = e_b_kwh > 0.0 and p_b_kw > 0.0 and soc > reserve_soc + 1e-9

        discharge = 0.0
        if can_discharge and (need_peak_shave or high_price):
            discharge_headroom = max(0.0, (soc - reserve_soc) * eta_dis / dt)
            discharge = min(remaining_load, p_b_kw, discharge_headroom)
            soc -= (discharge / eta_dis) * dt
            remaining_load -= discharge

        grid_import = remaining_load

        grid_charge = 0.0
        if params["allow_grid_charging"] and e_b_kwh > 0.0 and p_b_kw > 0.0:
            low_price = price[t] <= low_price_threshold
            needs_charge = soc < target_soc - 1e-9
            if low_price and needs_charge:
                charge_headroom = max(0.0, (soc_max - soc) / (eta_ch * dt))
                grid_charge_cap = max(0.0, p_b_kw - charge_from_pv)
                grid_charge = min(charge_headroom, grid_charge_cap)
                if params["limit_grid_charge_by_contract"]:
                    room = max(0.0, contract_limit - grid_import)
                    grid_charge = min(grid_charge, room)
                soc += grid_charge * eta_ch * dt
                grid_import += grid_charge

        curtailed = pv_surplus
        total_charge = charge_from_pv + grid_charge
        total_pv_used = pv_to_load + charge_from_pv

        g[t] = max(0.0, grid_import)
        pv_used[t] = max(0.0, total_pv_used)
        ch[t] = max(0.0, total_charge)
        dis[t] = max(0.0, discharge)
        soc_series[t] = soc
        cur[t] = max(0.0, curtailed)
        contract_violation_kw[t] = max(0.0, g[t] - contract_limit)

    energy_import_kwh = float(np.sum(g) * dt)
    energy_cost = float(np.sum(g * price) * dt)
    demand_charge_cost = float(params["monthly_demand_charge_per_kw"] * 12.0 * np.max(g))
    contract_penalty_cost = float(params["contract_violation_penalty_per_kw"] * np.max(contract_violation_kw))
    emissions_kg = float(np.sum(g * ef) * dt)

    return {
        "g_kw": g,
        "pv_used_kw": pv_used,
        "ch_kw": ch,
        "dis_kw": dis,
        "soc_kwh": soc_series,
        "cur_kw": cur,
        "contract_violation_kw": contract_violation_kw,
        "energy_import_kwh": energy_import_kwh,
        "energy_cost_usd": energy_cost,
        "demand_charge_cost_usd": demand_charge_cost,
        "contract_penalty_cost_usd": contract_penalty_cost,
        "emissions_kg": emissions_kg,
        "peak_grid_kw": float(np.max(g)),
    }


def simulate_island_scenario(candidate: Tuple[float, float, float],
                             df: pd.DataFrame,
                             scenario: Dict[str, Any],
                             grid_soc_series: Optional[np.ndarray],
                             params: Dict[str, float]) -> Dict[str, Any]:
    x_pv_kw, e_b_kwh, p_b_kw = [float(v) for v in candidate]
    dt = float(df["dt_hours"].iloc[0])
    eta_ch = params["eta_ch"]
    eta_dis = params["eta_dis"]
    soc_min = params["soc_min"] * e_b_kwh
    soc_max = params["soc_max"] * e_b_kwh

    start_idx = int(scenario["start_idx"])
    n_steps = int(scenario["n_steps"])
    end_idx = min(len(df), start_idx + n_steps)

    if params["island_initial_soc_policy"] == "from_grid" and grid_soc_series is not None and len(grid_soc_series) > start_idx:
        soc = float(np.clip(grid_soc_series[start_idx], soc_min, soc_max))
    else:
        soc = float(np.clip(params["island_initial_soc_ratio"] * e_b_kwh, soc_min, soc_max))

    load = df["load_kw"].iloc[start_idx:end_idx].to_numpy(dtype=float)
    phi = df["pv_availability_pu"].iloc[start_idx:end_idx].to_numpy(dtype=float)
    crit_ratio = float(scenario.get("critical_load_ratio", 0.40))
    critical_load = load * crit_ratio

    m = len(critical_load)
    ch = np.zeros(m, dtype=float)
    dis = np.zeros(m, dtype=float)
    soc_series = np.zeros(m, dtype=float)
    cur = np.zeros(m, dtype=float)
    ls = np.zeros(m, dtype=float)
    pv_used = np.zeros(m, dtype=float)

    for k in range(m):
        pv_potential = max(0.0, phi[k] * x_pv_kw)
        pv_to_load = min(critical_load[k], pv_potential)
        remaining_load = critical_load[k] - pv_to_load
        pv_surplus = pv_potential - pv_to_load

        charge_from_pv = 0.0
        if e_b_kwh > 0.0 and p_b_kw > 0.0 and pv_surplus > 0.0:
            charge_headroom = max(0.0, (soc_max - soc) / (eta_ch * dt))
            charge_from_pv = min(pv_surplus, p_b_kw, charge_headroom)
            soc += charge_from_pv * eta_ch * dt
            pv_surplus -= charge_from_pv

        discharge = 0.0
        if e_b_kwh > 0.0 and p_b_kw > 0.0 and remaining_load > 0.0 and soc > soc_min + 1e-9:
            discharge_headroom = max(0.0, (soc - soc_min) * eta_dis / dt)
            discharge = min(remaining_load, p_b_kw, discharge_headroom)
            soc -= (discharge / eta_dis) * dt
            remaining_load -= discharge

        lost = max(0.0, remaining_load)

        ch[k] = charge_from_pv
        dis[k] = discharge
        soc_series[k] = soc
        cur[k] = max(0.0, pv_surplus)
        ls[k] = lost
        pv_used[k] = pv_to_load + charge_from_pv

    critical_energy = float(np.sum(critical_load) * dt)
    lost_energy = float(np.sum(ls) * dt)
    lpsp = lost_energy / critical_energy if critical_energy > 1e-12 else 1.0

    return {
        "name": scenario["name"],
        "start_idx": start_idx,
        "n_steps": m,
        "critical_load_kw": critical_load,
        "pv_used_kw": pv_used,
        "ch_kw": ch,
        "dis_kw": dis,
        "soc_kwh": soc_series,
        "cur_kw": cur,
        "ls_kw": ls,
        "critical_energy_kwh": critical_energy,
        "lost_energy_kwh": lost_energy,
        "lpsp": float(lpsp),
        "weight": float(scenario["weight"]),
    }


def evaluate_candidate(candidate: Tuple[float, float, float],
                       df: pd.DataFrame,
                       scenarios: List[Dict[str, Any]],
                       params: Dict[str, float]) -> Tuple[Tuple[float, float, float], Dict[str, Any]]:
    x_pv_kw, e_b_kwh, p_b_kw = [max(0.0, float(v)) for v in candidate]

    grid_result = dispatch_grid_mode((x_pv_kw, e_b_kwh, p_b_kw), df, params)
    pv_cost = annualized_pv_cost(x_pv_kw, params)
    bess_cost = annualized_bess_cost(e_b_kwh, p_b_kw, params)

    island_results = [
        simulate_island_scenario(
            (x_pv_kw, e_b_kwh, p_b_kw),
            df,
            scenario,
            grid_result["soc_kwh"],
            params,
        )
        for scenario in scenarios
    ]

    weighted_lost = sum(r["weight"] * r["lost_energy_kwh"] for r in island_results)
    weighted_critical = sum(r["weight"] * r["critical_energy_kwh"] for r in island_results)
    aggregate_lpsp = weighted_lost / weighted_critical if weighted_critical > 1e-12 else 1.0

    f1 = pv_cost + bess_cost + grid_result["energy_cost_usd"] + grid_result["demand_charge_cost_usd"] + grid_result["contract_penalty_cost_usd"]
    f2 = grid_result["emissions_kg"]
    f3 = float(grid_result["energy_import_kwh"])

    metrics = {
        "candidate": (x_pv_kw, e_b_kwh, p_b_kw),
        "pv_cost_usd_per_year": pv_cost,
        "bess_cost_usd_per_year": bess_cost,
        "grid_result": grid_result,
        "island_results": island_results,
        "aggregate_lpsp": aggregate_lpsp,
        "f3_energy_import_kwh": f3,
    }
    return (float(f1), float(f2), float(f3)), metrics


# ---------------------------------------------------------------------------
# Custom NSGA-II implementation
# ---------------------------------------------------------------------------

def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    return np.all(a <= b) and np.any(a < b)


def fast_non_dominated_sort(objectives: np.ndarray) -> Tuple[List[List[int]], np.ndarray]:
    n = len(objectives)
    S = [[] for _ in range(n)]
    n_dom = np.zeros(n, dtype=int)
    rank = np.zeros(n, dtype=int)
    fronts: List[List[int]] = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(objectives[p], objectives[q]):
                S[p].append(q)
            elif dominates(objectives[q], objectives[p]):
                n_dom[p] += 1
        if n_dom[p] == 0:
            rank[p] = 0
            fronts[0].append(p)

    i = 0
    while i < len(fronts) and len(fronts[i]) > 0:
        next_front = []
        for p in fronts[i]:
            for q in S[p]:
                n_dom[q] -= 1
                if n_dom[q] == 0:
                    rank[q] = i + 1
                    next_front.append(q)
        if next_front:
            fronts.append(next_front)
        i += 1

    return fronts, rank


def crowding_distance(objectives: np.ndarray, front: List[int]) -> np.ndarray:
    distance = np.zeros(len(front), dtype=float)
    if len(front) == 0:
        return distance
    if len(front) <= 2:
        distance[:] = np.inf
        return distance

    front_obj = objectives[front]
    n_obj = front_obj.shape[1]
    for m in range(n_obj):
        idx = np.argsort(front_obj[:, m])
        distance[idx[0]] = np.inf
        distance[idx[-1]] = np.inf
        min_val = front_obj[idx[0], m]
        max_val = front_obj[idx[-1], m]
        if abs(max_val - min_val) < 1e-12:
            continue
        for i in range(1, len(front) - 1):
            prev_val = front_obj[idx[i - 1], m]
            next_val = front_obj[idx[i + 1], m]
            distance[idx[i]] += (next_val - prev_val) / (max_val - min_val)
    return distance


def tournament_select(population: np.ndarray,
                      ranks: np.ndarray,
                      crowding: np.ndarray,
                      rng: random.Random) -> int:
    i, j = rng.randrange(len(population)), rng.randrange(len(population))
    if ranks[i] < ranks[j]:
        return i
    if ranks[j] < ranks[i]:
        return j
    if crowding[i] > crowding[j]:
        return i
    if crowding[j] > crowding[i]:
        return j
    return i if rng.random() < 0.5 else j


def sbx_crossover(parent1: np.ndarray,
                  parent2: np.ndarray,
                  lower: np.ndarray,
                  upper: np.ndarray,
                  eta: float,
                  rng: random.Random) -> Tuple[np.ndarray, np.ndarray]:
    child1 = parent1.copy()
    child2 = parent2.copy()
    n_var = len(parent1)

    for i in range(n_var):
        if rng.random() <= 0.5 and abs(parent1[i] - parent2[i]) > 1e-14:
            x1 = min(parent1[i], parent2[i])
            x2 = max(parent1[i], parent2[i])
            xl = lower[i]
            xu = upper[i]
            rand = rng.random()

            beta = 1.0 + (2.0 * (x1 - xl) / (x2 - x1))
            alpha = 2.0 - beta ** (-(eta + 1.0))
            if rand <= 1.0 / alpha:
                betaq = (rand * alpha) ** (1.0 / (eta + 1.0))
            else:
                betaq = (1.0 / (2.0 - rand * alpha)) ** (1.0 / (eta + 1.0))
            c1 = 0.5 * ((x1 + x2) - betaq * (x2 - x1))

            beta = 1.0 + (2.0 * (xu - x2) / (x2 - x1))
            alpha = 2.0 - beta ** (-(eta + 1.0))
            if rand <= 1.0 / alpha:
                betaq = (rand * alpha) ** (1.0 / (eta + 1.0))
            else:
                betaq = (1.0 / (2.0 - rand * alpha)) ** (1.0 / (eta + 1.0))
            c2 = 0.5 * ((x1 + x2) + betaq * (x2 - x1))

            c1 = min(max(c1, xl), xu)
            c2 = min(max(c2, xl), xu)

            if rng.random() <= 0.5:
                child1[i], child2[i] = c2, c1
            else:
                child1[i], child2[i] = c1, c2

    return child1, child2


def polynomial_mutation(individual: np.ndarray,
                        lower: np.ndarray,
                        upper: np.ndarray,
                        eta: float,
                        pm: float,
                        rng: random.Random) -> np.ndarray:
    mutant = individual.copy()
    for i in range(len(mutant)):
        if rng.random() < pm:
            x = mutant[i]
            xl = lower[i]
            xu = upper[i]
            if xu - xl < 1e-14:
                continue
            delta1 = (x - xl) / (xu - xl)
            delta2 = (xu - x) / (xu - xl)
            rand = rng.random()
            mut_pow = 1.0 / (eta + 1.0)

            if rand < 0.5:
                xy = 1.0 - delta1
                val = 2.0 * rand + (1.0 - 2.0 * rand) * (xy ** (eta + 1.0))
                deltaq = val ** mut_pow - 1.0
            else:
                xy = 1.0 - delta2
                val = 2.0 * (1.0 - rand) + 2.0 * (rand - 0.5) * (xy ** (eta + 1.0))
                deltaq = 1.0 - val ** mut_pow

            x = x + deltaq * (xu - xl)
            mutant[i] = min(max(x, xl), xu)
    return mutant


def evaluate_population(population: np.ndarray,
                        df: pd.DataFrame,
                        scenarios: List[Dict[str, Any]],
                        params: Dict[str, float],
                        cache: Dict[Tuple[float, float, float], Tuple[Tuple[float, float, float], Dict[str, Any]]]) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    objectives = np.zeros((len(population), 3), dtype=float)
    metrics_list: List[Dict[str, Any]] = []

    for i, ind in enumerate(population):
        key = tuple(round(float(v), 6) for v in ind.tolist())
        if key not in cache:
            cache[key] = evaluate_candidate(tuple(ind.tolist()), df, scenarios, params)
        obj, metrics = cache[key]
        objectives[i, :] = obj
        metrics_list.append(metrics)
    return objectives, metrics_list


def environmental_selection(population: np.ndarray,
                            objectives: np.ndarray,
                            pop_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    fronts, rank = fast_non_dominated_sort(objectives)
    selected_indices: List[int] = []
    crowding_full = np.zeros(len(population), dtype=float)

    for front in fronts:
        if len(selected_indices) + len(front) <= pop_size:
            cd = crowding_distance(objectives, front)
            for local_idx, global_idx in enumerate(front):
                crowding_full[global_idx] = cd[local_idx]
            selected_indices.extend(front)
        else:
            cd = crowding_distance(objectives, front)
            order = np.argsort(-cd)
            needed = pop_size - len(selected_indices)
            chosen_local = order[:needed]
            for local_idx, global_idx in enumerate(front):
                crowding_full[global_idx] = cd[local_idx]
            selected_indices.extend([front[k] for k in chosen_local])
            break

    selected_indices = np.array(selected_indices, dtype=int)
    return population[selected_indices], objectives[selected_indices], crowding_full[selected_indices]


def run_nsga2(df: pd.DataFrame,
              scenarios: List[Dict[str, Any]],
              params: Dict[str, float],
              bounds: Dict[str, Tuple[float, float]],
              ga_cfg: Dict[str, Any]) -> Tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    rng = random.Random(ga_cfg["seed"])
    np.random.seed(ga_cfg["seed"])

    lower = np.array([bounds["pv_kw"][0], bounds["bess_kwh"][0], bounds["bess_kw"][0]], dtype=float)
    upper = np.array([bounds["pv_kw"][1], bounds["bess_kwh"][1], bounds["bess_kw"][1]], dtype=float)

    def random_population(size: int) -> np.ndarray:
        return lower + (upper - lower) * np.random.rand(size, len(lower))

    cache: Dict[Tuple[float, float, float], Tuple[Tuple[float, float, float], Dict[str, Any]]] = {}

    population = random_population(ga_cfg["population_size"])
    objectives, _ = evaluate_population(population, df, scenarios, params, cache)
    population, objectives, crowding = environmental_selection(population, objectives, ga_cfg["population_size"])

    history = []
    for gen in range(1, ga_cfg["n_generations"] + 1):
        fronts, ranks = fast_non_dominated_sort(objectives)
        crowding = np.zeros(len(population), dtype=float)
        for front in fronts:
            cd = crowding_distance(objectives, front)
            for local_idx, global_idx in enumerate(front):
                crowding[global_idx] = cd[local_idx]

        offspring = []
        while len(offspring) < ga_cfg["population_size"]:
            i1 = tournament_select(population, ranks, crowding, rng)
            i2 = tournament_select(population, ranks, crowding, rng)
            p1 = population[i1]
            p2 = population[i2]

            if rng.random() < ga_cfg["crossover_prob"]:
                c1, c2 = sbx_crossover(p1, p2, lower, upper, ga_cfg["sbx_eta"], rng)
            else:
                c1, c2 = p1.copy(), p2.copy()

            c1 = polynomial_mutation(c1, lower, upper, ga_cfg["poly_eta"], ga_cfg["mutation_prob"] / len(lower), rng)
            c2 = polynomial_mutation(c2, lower, upper, ga_cfg["poly_eta"], ga_cfg["mutation_prob"] / len(lower), rng)

            offspring.append(c1)
            if len(offspring) < ga_cfg["population_size"]:
                offspring.append(c2)

        offspring = np.array(offspring, dtype=float)
        offspring_obj, _ = evaluate_population(offspring, df, scenarios, params, cache)

        merged_pop = np.vstack([population, offspring])
        merged_obj = np.vstack([objectives, offspring_obj])

        population, objectives, _ = environmental_selection(merged_pop, merged_obj, ga_cfg["population_size"])

        history.append({
            "generation": gen,
            "f1_min": float(np.min(objectives[:, 0])),
            "f2_min": float(np.min(objectives[:, 1])),
            "f3_min": float(np.min(objectives[:, 2])),
        })

    fronts, _ = fast_non_dominated_sort(objectives)
    pareto_idx = fronts[0] if len(fronts) > 0 else list(range(len(population)))
    pareto_pop = population[pareto_idx]
    pareto_obj = objectives[pareto_idx]

    rows = []
    for ind, obj in zip(pareto_pop, pareto_obj):
        key = tuple(round(float(v), 6) for v in ind.tolist())
        if key not in cache:
            cache[key] = evaluate_candidate(tuple(ind.tolist()), df, scenarios, params)
        _, metrics = cache[key]
        rows.append({
            "X_pv_kw": float(ind[0]),
            "E_b_kwh": float(ind[1]),
            "P_b_kw": float(ind[2]),
            "f1_cost_usd_per_year": float(obj[0]),
            "f2_emissions_kg_per_year": float(obj[1]),
            F3_OBJECTIVE_COLUMN: float(obj[2]),
            "peak_grid_kw": float(metrics["grid_result"]["peak_grid_kw"]),
            "energy_import_kwh": float(metrics["grid_result"]["energy_import_kwh"]),
            LPSP_METRIC_COLUMN: float(metrics.get("aggregate_lpsp", np.nan)),
            "annual_energy_cost_usd": float(metrics["grid_result"]["energy_cost_usd"]),
            "annual_pv_cost_usd": float(metrics["pv_cost_usd_per_year"]),
            "annual_bess_cost_usd": float(metrics["bess_cost_usd_per_year"]),
        })

    results_df = pd.DataFrame(rows)
    if not results_df.empty:
        results_df = (
            results_df
            .drop_duplicates()
            .sort_values(by=get_objective_columns(results_df))
            .reset_index(drop=True)
        )
    history_df = pd.DataFrame(history)
    return population, history_df, results_df


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------

def choose_compromise_solution(results_df: pd.DataFrame,
                               weights: Tuple[float, float, float] = (1/3, 1/3, 1/3)) -> pd.Series:
    if results_df.empty:
        raise ValueError("Pareto results are empty.")
    data = results_df[get_objective_columns(results_df)].copy()
    norm = (data - data.min()) / (data.max() - data.min() + 1e-9)
    score = weights[0] * norm.iloc[:, 0] + weights[1] * norm.iloc[:, 1] + weights[2] * norm.iloc[:, 2]
    idx = int(score.idxmin())
    return results_df.loc[idx]


def plot_pareto(results_df: pd.DataFrame) -> None:
    if results_df.empty:
        print("No Pareto results to plot.")
        return
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(
        results_df["f1_cost_usd_per_year"],
        results_df["f2_emissions_kg_per_year"],
        results_df[F3_OBJECTIVE_COLUMN],
        c=results_df[F3_OBJECTIVE_COLUMN],
    )
    ax.set_xlabel("f1 cost [$ per year]")
    ax.set_ylabel("f2 emissions [kg CO2 per year]")
    ax.set_zlabel("f3 total grid energy imported [kWh]")
    fig.colorbar(sc, ax=ax, shrink=0.7, label="f3 energy import [kWh]")
    plt.tight_layout()
    plt.show()


def plot_dispatch_window(df: pd.DataFrame,
                         grid_result: Dict[str, Any],
                         start_idx: int,
                         n_steps: int,
                         title: str = "Grid-connected dispatch window") -> None:
    end_idx = min(len(df), start_idx + n_steps)
    idx = df.index[start_idx:end_idx]
    plt.figure(figsize=(12, 4))
    plt.plot(idx, df["load_kw"].iloc[start_idx:end_idx].to_numpy(), label="Load [kW]")
    plt.plot(idx, grid_result["g_kw"][start_idx:end_idx], label="Grid import [kW]")
    plt.plot(idx, grid_result["pv_used_kw"][start_idx:end_idx], label="PV used [kW]")
    plt.plot(idx, grid_result["dis_kw"][start_idx:end_idx], label="Battery discharge [kW]")
    plt.plot(idx, grid_result["ch_kw"][start_idx:end_idx], label="Battery charge [kW]")
    plt.title(title)
    plt.legend(loc="upper right", ncol=3)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(12, 3))
    plt.plot(idx, grid_result["soc_kwh"][start_idx:end_idx], label="SOC [kWh]")
    plt.title("Battery SOC")
    plt.legend()
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Default configuration
# ---------------------------------------------------------------------------

DEFAULT_MODEL_PARAMS: Dict[str, float] = {
    "discount_rate": 0.08,
    "pv_life_years": 25,
    "bess_life_years": 12,
    "pv_capex_per_kw": 1400.0,
    "pv_fixed_om_per_kw_year": 18.0,
    "bess_capex_per_kwh": 260.0,
    "bess_power_capex_per_kw": 160.0,
    "bess_fixed_om_per_kwh_year": 8.0,
    "bess_fixed_om_per_kw_year": 5.0,
    "eta_ch": 0.95,
    "eta_dis": 0.95,
    "soc_min": 0.10,
    "soc_max": 0.90,
    "initial_soc_ratio": 0.50,
    "target_soc_ratio": 0.60,
    "island_reserve_soc_ratio": 0.30,
    "allow_grid_charging": True,
    "limit_grid_charge_by_contract": True,
    "contract_limit_kw": 1200.0,
    "contract_violation_penalty_per_kw": 1000.0,
    "monthly_demand_charge_per_kw": 0.0,
    "discharge_price_quantile": 0.75,
    "grid_charge_price_quantile": 0.25,
    "island_initial_soc_policy": "from_grid",
    "island_initial_soc_ratio": 0.80,
}

DEFAULT_BOUNDS = {
    "pv_kw": (0.0, 3000.0),
    "bess_kwh": (0.0, 12000.0),
    "bess_kw": (0.0, 3000.0),
}

DEFAULT_GA_CFG = {
    "seed": 42,
    "population_size": 80,
    "n_generations": 40,
    "crossover_prob": 0.90,
    "mutation_prob": 0.20,
    "sbx_eta": 20.0,
    "poly_eta": 20.0,
}


def run_example(use_synthetic_data: bool = True) -> Dict[str, Any]:
    if use_synthetic_data:
        df = generate_synthetic_data(year=2024, freq="1h", seed=42)
    else:
        raise ValueError(
            "For real data use load_real_data(...) and then pass the dataframe to run_nsga2(...)."
        )

    scenarios = create_outage_scenarios(df, durations_hours=[4, 8, 24], critical_load_ratio=0.40)
    pop, history_df, results_df = run_nsga2(
        df=df,
        scenarios=scenarios,
        params=DEFAULT_MODEL_PARAMS,
        bounds=DEFAULT_BOUNDS,
        ga_cfg=DEFAULT_GA_CFG,
    )

    compromise = choose_compromise_solution(results_df)
    objs, metrics = evaluate_candidate(
        (compromise["X_pv_kw"], compromise["E_b_kwh"], compromise["P_b_kw"]),
        df,
        scenarios,
        DEFAULT_MODEL_PARAMS,
    )

    return {
        "data": df,
        "scenarios": scenarios,
        "population": pop,
        "history": history_df,
        "pareto_results": results_df,
        "compromise_solution": compromise,
        "compromise_metrics": metrics,
        "compromise_objectives": objs,
        "symbol_table": build_symbol_table(),
    }


if __name__ == "__main__":
    outputs = run_example(use_synthetic_data=True)
    print(outputs["pareto_results"].head())


# ---------------------------------------------------------------------------
# Additional multi-objective algorithms and benchmark suite
# ---------------------------------------------------------------------------

import time


def build_algorithm_symbol_table() -> pd.DataFrame:
    rows = [
        ("A", "Set", "Set of compared algorithms", "-", "For example {MOPWO, NSGA-II, MOPSO, MOEA/D, SPEA2, GDE3}"),
        ("a", "Index", "Algorithm index", "-", "Benchmark index"),
        ("N_pop", "Parameter", "Population size", "-", "Used by all population-based algorithms"),
        ("N_gen", "Parameter", "Number of generations or iterations", "-", "Stopping criterion"),
        ("HV", "Metric", "Approximate hypervolume of the non-dominated set", "-", "Larger is better"),
        ("IGD*", "Metric", "Approximate inverted generational distance against the union reference front", "-", "Smaller is better"),
        ("S", "Metric", "Spacing metric of the non-dominated set", "-", "Smaller is better"),
        ("CPU", "Metric", "Wall-clock runtime", "s", "Smaller is better"),
        ("F^*", "Set", "Union non-dominated reference front across all algorithms", "-", "Used for IGD*"),
        ("lambda", "Parameter", "Weight vector in MOEA/D decomposition", "-", "Elements sum to 1"),
        ("v_i", "State variable", "Particle velocity of particle i in MOPSO", "decision-space units", "Velocity update"),
        ("pbest_i", "State variable", "Personal best of particle i in MOPSO", "decision-space units", "Archive update"),
        ("A_ext", "Set", "External archive in MOPSO", "-", "Stores non-dominated solutions"),
        ("C_k", "State variable", "Centroid k in MOPWO", "decision-space units", "Computed by K-means"),
        ("beta", "Parameter", "Levy-flight exponent in MOPWO", "-", "Controls heavy-tailed step sizes"),
        ("S_i^{SPEA2}", "State variable", "Strength value of individual i in SPEA2", "-", "Number of solutions dominated by i"),
        ("R_i^{SPEA2}", "State variable", "Raw fitness value of individual i in SPEA2", "-", "Sum of strengths of dominators"),
        ("D_i^{SPEA2}", "State variable", "Density term of individual i in SPEA2", "-", "Based on k-th nearest-neighbor distance"),
        ("F_i^{SPEA2}", "State variable", "Final SPEA2 fitness of individual i", "-", "Lower is better"),
        ("x_i^{tar}", "State variable", "Target vector i in GDE3", "decision-space units", "Current parent vector"),
        ("u_i^{GDE3}", "State variable", "Trial vector i in GDE3", "decision-space units", "Generated by DE mutation and crossover"),
        ("F_DE", "Parameter", "Differential evolution scale factor", "-", "Used in GDE3 and MOEA/D"),
        ("CR", "Parameter", "Binomial crossover rate", "-", "Used in GDE3 and MOEA/D"),
    ]
    return pd.DataFrame(rows, columns=["Symbol", "Category", "Definition", "Unit", "Notes"])


def build_full_symbol_table() -> pd.DataFrame:
    return pd.concat([build_symbol_table(), build_algorithm_symbol_table()], ignore_index=True)


def logistic_initialization(pop_size: int,
                            lower: np.ndarray,
                            upper: np.ndarray,
                            seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    nd = len(lower)
    x = np.zeros((pop_size, nd), dtype=float)
    x[0, :] = rng.random(nd)
    a = 4.0
    for i in range(pop_size - 1):
        x[i + 1, :] = a * x[i, :] * (1.0 - x[i, :])
    return lower + x * (upper - lower)


def simple_bounds_vec(x: np.ndarray,
                      lower: np.ndarray,
                      upper: np.ndarray) -> np.ndarray:
    return np.minimum(np.maximum(x, lower), upper)


def levy_flight_vec(nd: int,
                    beta: float = 1.5,
                    rng: Optional[np.random.Generator] = None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    num = math.gamma(1.0 + beta) * math.sin(math.pi * beta / 2.0)
    den = math.gamma((1.0 + beta) / 2.0) * beta * (2.0 ** ((beta - 1.0) / 2.0))
    sigma_u = (num / den) ** (1.0 / beta)
    u = rng.normal(0.0, sigma_u, size=nd)
    v = rng.normal(0.0, 1.0, size=nd)
    return u / (np.abs(v) ** (1.0 / beta) + 1e-12)


def _kmeans_centroids(X: np.ndarray,
                      k: int,
                      seed: int = 42,
                      max_iter: int = 30,
                      n_init: int = 4) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    if n == 0:
        raise ValueError("Cannot run k-means on an empty array.")
    k = int(max(1, min(k, n)))
    rng = np.random.default_rng(seed)
    best_inertia = np.inf
    best_centroids = None

    for _ in range(max(1, n_init)):
        idx = rng.choice(n, size=k, replace=False)
        centroids = X[idx].copy()
        for _ in range(max_iter):
            distances = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
            labels = distances.argmin(axis=1)
            new_centroids = centroids.copy()
            for j in range(k):
                members = X[labels == j]
                if len(members) > 0:
                    new_centroids[j] = members.mean(axis=0)
                else:
                    new_centroids[j] = X[rng.integers(0, n)]
            if np.allclose(new_centroids, centroids, atol=1e-8):
                centroids = new_centroids
                break
            centroids = new_centroids
        distances = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        inertia = float(np.min(distances, axis=1).sum())
        if inertia < best_inertia:
            best_inertia = inertia
            best_centroids = centroids.copy()

    return best_centroids if best_centroids is not None else X[:k].copy()


def get_first_front(population: np.ndarray,
                    objectives: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    fronts, _ = fast_non_dominated_sort(objectives)
    if not fronts:
        return population.copy(), objectives.copy()
    idx = np.array(fronts[0], dtype=int)
    return population[idx].copy(), objectives[idx].copy()


def truncate_front_by_crowding(population: np.ndarray,
                               objectives: np.ndarray,
                               max_size: int) -> Tuple[np.ndarray, np.ndarray]:
    if len(population) <= max_size:
        return population.copy(), objectives.copy()
    fronts, _ = fast_non_dominated_sort(objectives)
    if not fronts or len(fronts[0]) == 0:
        order = np.argsort(objectives[:, 0])
        idx = order[:max_size]
        return population[idx].copy(), objectives[idx].copy()

    idx0 = np.array(fronts[0], dtype=int)
    front_pop = population[idx0]
    front_obj = objectives[idx0]
    if len(front_pop) <= max_size:
        return front_pop, front_obj

    cd = crowding_distance(front_obj, list(range(len(front_obj))))
    order = np.argsort(-cd)[:max_size]
    return front_pop[order].copy(), front_obj[order].copy()


def build_results_df_from_population(population: np.ndarray,
                                     objectives: np.ndarray,
                                     df: pd.DataFrame,
                                     scenarios: List[Dict[str, Any]],
                                     params: Dict[str, float],
                                     cache: Dict[Tuple[float, float, float], Tuple[Tuple[float, float, float], Dict[str, Any]]],
                                     algorithm_name: Optional[str] = None) -> pd.DataFrame:
    pareto_pop, pareto_obj = get_first_front(population, objectives)
    rows = []
    for ind, obj in zip(pareto_pop, pareto_obj):
        key = tuple(round(float(v), 6) for v in ind.tolist())
        if key not in cache:
            cache[key] = evaluate_candidate(tuple(ind.tolist()), df, scenarios, params)
        _, metrics = cache[key]
        row = {
            "X_pv_kw": float(ind[0]),
            "E_b_kwh": float(ind[1]),
            "P_b_kw": float(ind[2]),
            "f1_cost_usd_per_year": float(obj[0]),
            "f2_emissions_kg_per_year": float(obj[1]),
            F3_OBJECTIVE_COLUMN: float(obj[2]),
            "peak_grid_kw": float(metrics["grid_result"]["peak_grid_kw"]),
            "energy_import_kwh": float(metrics["grid_result"]["energy_import_kwh"]),
            LPSP_METRIC_COLUMN: float(metrics.get("aggregate_lpsp", np.nan)),
            "annual_energy_cost_usd": float(metrics["grid_result"]["energy_cost_usd"]),
            "annual_pv_cost_usd": float(metrics["pv_cost_usd_per_year"]),
            "annual_bess_cost_usd": float(metrics["bess_cost_usd_per_year"]),
        }
        if algorithm_name is not None:
            row["algorithm"] = algorithm_name
        rows.append(row)

    results_df = pd.DataFrame(rows)
    if results_df.empty:
        return results_df

    results_df = (
        results_df
        .drop_duplicates()
        .sort_values(by=get_objective_columns(results_df))
        .reset_index(drop=True)
    )
    return results_df


def run_mopso(df: pd.DataFrame,
              scenarios: List[Dict[str, Any]],
              params: Dict[str, float],
              bounds: Dict[str, Tuple[float, float]],
              pso_cfg: Dict[str, Any]) -> Tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(int(pso_cfg.get("seed", 42)))

    lower = np.array([bounds["pv_kw"][0], bounds["bess_kwh"][0], bounds["bess_kw"][0]], dtype=float)
    upper = np.array([bounds["pv_kw"][1], bounds["bess_kwh"][1], bounds["bess_kw"][1]], dtype=float)
    n_var = len(lower)
    n_pop = int(pso_cfg.get("population_size", 60))
    n_gen = int(pso_cfg.get("n_generations", 30))
    w = float(pso_cfg.get("inertia_weight", 0.72))
    c1 = float(pso_cfg.get("c1", 1.6))
    c2 = float(pso_cfg.get("c2", 1.6))
    archive_size = int(pso_cfg.get("archive_size", n_pop))
    vmax = (upper - lower) * float(pso_cfg.get("velocity_clamp_frac", 0.20))

    population = lower + rng.random((n_pop, n_var)) * (upper - lower)
    velocity = rng.uniform(-1.0, 1.0, size=(n_pop, n_var)) * vmax

    cache: Dict[Tuple[float, float, float], Tuple[Tuple[float, float, float], Dict[str, Any]]] = {}
    objectives, _ = evaluate_population(population, df, scenarios, params, cache)

    pbest_pos = population.copy()
    pbest_obj = objectives.copy()

    archive_pop, archive_obj = get_first_front(population, objectives)
    archive_pop, archive_obj = truncate_front_by_crowding(archive_pop, archive_obj, archive_size)

    history = []
    for gen in range(1, n_gen + 1):
        # Leader selection by crowding-distance preference.
        if len(archive_pop) == 0:
            archive_pop = population.copy()
            archive_obj = objectives.copy()
        if len(archive_pop) == 1:
            leader_indices = np.zeros(n_pop, dtype=int)
        else:
            cd = crowding_distance(archive_obj, list(range(len(archive_obj))))
            cd = np.where(np.isfinite(cd), cd, np.max(cd[np.isfinite(cd)]) if np.isfinite(cd).any() else 1.0)
            probs = cd + 1e-6
            probs = probs / probs.sum()
            leader_indices = rng.choice(len(archive_pop), size=n_pop, replace=True, p=probs)

        for i in range(n_pop):
            leader = archive_pop[leader_indices[i]]
            r1 = rng.random(n_var)
            r2 = rng.random(n_var)
            velocity[i] = (
                w * velocity[i]
                + c1 * r1 * (pbest_pos[i] - population[i])
                + c2 * r2 * (leader - population[i])
            )
            velocity[i] = np.clip(velocity[i], -vmax, vmax)
            population[i] = population[i] + velocity[i]
            population[i] = simple_bounds_vec(population[i], lower, upper)

        objectives, _ = evaluate_population(population, df, scenarios, params, cache)

        for i in range(n_pop):
            curr = objectives[i]
            best = pbest_obj[i]
            if dominates(curr, best):
                pbest_pos[i] = population[i].copy()
                pbest_obj[i] = curr.copy()
            elif (not dominates(best, curr)) and (rng.random() < 0.5):
                pbest_pos[i] = population[i].copy()
                pbest_obj[i] = curr.copy()

        merged_pop = np.vstack([archive_pop, population, pbest_pos])
        merged_obj = np.vstack([archive_obj, objectives, pbest_obj])
        archive_pop, archive_obj = get_first_front(merged_pop, merged_obj)
        archive_pop, archive_obj = truncate_front_by_crowding(archive_pop, archive_obj, archive_size)

        history.append({
            "generation": gen,
            "f1_min": float(np.min(archive_obj[:, 0])) if len(archive_obj) else float(np.min(objectives[:, 0])),
            "f2_min": float(np.min(archive_obj[:, 1])) if len(archive_obj) else float(np.min(objectives[:, 1])),
            "f3_min": float(np.min(archive_obj[:, 2])) if len(archive_obj) else float(np.min(objectives[:, 2])),
        })

    results_df = build_results_df_from_population(
        archive_pop, archive_obj, df, scenarios, params, cache, algorithm_name="MOPSO"
    )
    history_df = pd.DataFrame(history)
    return archive_pop, history_df, results_df


def _generate_weight_vectors(n_vectors: int,
                             n_obj: int,
                             seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    W = rng.dirichlet(alpha=np.ones(n_obj), size=n_vectors)
    W = np.maximum(W, 1e-6)
    W = W / W.sum(axis=1, keepdims=True)
    return W


def _tchebycheff(obj: np.ndarray,
                 weight: np.ndarray,
                 ideal: np.ndarray) -> float:
    weight = np.maximum(weight, 1e-6)
    return float(np.max(weight * np.abs(obj - ideal)))


def _binomial_crossover(target: np.ndarray,
                        donor: np.ndarray,
                        cr: float,
                        rng: np.random.Generator) -> np.ndarray:
    n_var = len(target)
    j_rand = rng.integers(0, n_var)
    trial = target.copy()
    for j in range(n_var):
        if rng.random() < cr or j == j_rand:
            trial[j] = donor[j]
    return trial


def run_moead(df: pd.DataFrame,
              scenarios: List[Dict[str, Any]],
              params: Dict[str, float],
              bounds: Dict[str, Tuple[float, float]],
              moead_cfg: Dict[str, Any]) -> Tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(int(moead_cfg.get("seed", 42)))
    lower = np.array([bounds["pv_kw"][0], bounds["bess_kwh"][0], bounds["bess_kw"][0]], dtype=float)
    upper = np.array([bounds["pv_kw"][1], bounds["bess_kwh"][1], bounds["bess_kw"][1]], dtype=float)
    n_var = len(lower)

    n_pop = int(moead_cfg.get("population_size", 60))
    n_gen = int(moead_cfg.get("n_generations", 30))
    neighborhood_size = int(moead_cfg.get("neighborhood_size", max(3, min(15, n_pop // 4))))
    delta = float(moead_cfg.get("delta", 0.9))
    F_de = float(moead_cfg.get("de_scale", 0.5))
    CR = float(moead_cfg.get("crossover_rate", 0.9))
    mutation_prob = float(moead_cfg.get("mutation_prob", 0.15))
    poly_eta = float(moead_cfg.get("poly_eta", 20.0))

    W = _generate_weight_vectors(n_pop, 3, seed=int(moead_cfg.get("seed", 42)))
    distances = ((W[:, None, :] - W[None, :, :]) ** 2).sum(axis=2) ** 0.5
    B = np.argsort(distances, axis=1)[:, :neighborhood_size]

    population = lower + rng.random((n_pop, n_var)) * (upper - lower)
    cache: Dict[Tuple[float, float, float], Tuple[Tuple[float, float, float], Dict[str, Any]]] = {}
    objectives, _ = evaluate_population(population, df, scenarios, params, cache)
    ideal = np.min(objectives, axis=0)

    history = []
    for gen in range(1, n_gen + 1):
        for i in range(n_pop):
            if rng.random() < delta:
                pool = B[i]
            else:
                pool = np.arange(n_pop)
            if len(pool) < 3:
                pool = np.arange(n_pop)
            r = rng.choice(pool, size=3, replace=False)
            donor = population[r[0]] + F_de * (population[r[1]] - population[r[2]])
            donor = simple_bounds_vec(donor, lower, upper)
            child = _binomial_crossover(population[i], donor, CR, rng)
            child = polynomial_mutation(child, lower, upper, poly_eta, mutation_prob / n_var, random.Random(int(rng.integers(0, 10_000_000))))
            child = simple_bounds_vec(child, lower, upper)

            child_key = tuple(round(float(v), 6) for v in child.tolist())
            if child_key not in cache:
                cache[child_key] = evaluate_candidate(tuple(child.tolist()), df, scenarios, params)
            child_obj, _ = cache[child_key]
            child_obj = np.array(child_obj, dtype=float)

            ideal = np.minimum(ideal, child_obj)

            for j in B[i]:
                g_old = _tchebycheff(objectives[j], W[j], ideal)
                g_new = _tchebycheff(child_obj, W[j], ideal)
                if g_new <= g_old:
                    population[j] = child.copy()
                    objectives[j] = child_obj.copy()

        history.append({
            "generation": gen,
            "f1_min": float(np.min(objectives[:, 0])),
            "f2_min": float(np.min(objectives[:, 1])),
            "f3_min": float(np.min(objectives[:, 2])),
        })

    results_df = build_results_df_from_population(
        population, objectives, df, scenarios, params, cache, algorithm_name="MOEAD"
    )
    history_df = pd.DataFrame(history)
    return population, history_df, results_df


def run_mopwo(df: pd.DataFrame,
              scenarios: List[Dict[str, Any]],
              params: Dict[str, float],
              bounds: Dict[str, Tuple[float, float]],
              pwo_cfg: Dict[str, Any]) -> Tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(int(pwo_cfg.get("seed", 42)))
    lower = np.array([bounds["pv_kw"][0], bounds["bess_kwh"][0], bounds["bess_kw"][0]], dtype=float)
    upper = np.array([bounds["pv_kw"][1], bounds["bess_kwh"][1], bounds["bess_kw"][1]], dtype=float)
    n_var = len(lower)

    max_it = int(pwo_cfg.get("n_generations", 30))
    n_pop = int(pwo_cfg.get("population_size", 60))
    n_centroid = int(pwo_cfg.get("number_centroid", 3))
    levy_beta = float(pwo_cfg.get("levy_beta", 1.5))

    population = logistic_initialization(n_pop, lower, upper, seed=int(pwo_cfg.get("seed", 42)))
    cache: Dict[Tuple[float, float, float], Tuple[Tuple[float, float, float], Dict[str, Any]]] = {}
    objectives, _ = evaluate_population(population, df, scenarios, params, cache)
    population, objectives, _ = environmental_selection(population, objectives, n_pop)

    history = []
    for it in range(1, max_it + 1):
        fronts, _ = fast_non_dominated_sort(objectives)
        if fronts and len(fronts[0]) > 0:
            best_indices = np.array(fronts[0], dtype=int)
        else:
            best_indices = np.arange(len(population))
        best_sol = population[int(rng.choice(best_indices))].copy()
        best_cost = objectives[int(rng.choice(best_indices))].copy()

        centroids = _kmeans_centroids(population, k=n_centroid, seed=int(rng.integers(0, 10_000_000)))
        centroid_obj, _ = evaluate_population(centroids, df, scenarios, params, cache)
        c_fronts, _ = fast_non_dominated_sort(centroid_obj)
        if c_fronts and len(c_fronts[0]) > 0:
            c_idx = int(rng.choice(np.array(c_fronts[0], dtype=int)))
        else:
            c_idx = 0
        best_centroid = centroids[c_idx].copy()

        trial_pop = population.copy()
        trial_obj = objectives.copy()

        for i in range(n_pop):
            newsol = population[i].copy()
            if rng.random() > 0.5:
                if rng.random() > 0.5:
                    newsol = newsol + rng.random() * (best_sol - newsol) + rng.random() * (best_centroid - newsol)
                else:
                    sign = -1.0 if rng.integers(0, 2) == 0 else 1.0
                    newsol = best_sol + sign * levy_flight_vec(n_var, beta=(1.0 + rng.random()), rng=rng)
            else:
                Ar = (it / max_it) * (3.0 * rng.random() - 1.0)
                if abs(Ar) >= 0.5:
                    r = int(rng.integers(0, n_pop))
                    while r == i and n_pop > 1:
                        r = int(rng.integers(0, n_pop))
                    newsol = (
                        newsol
                        + (2.0 * rng.random(n_var) - 1.0) * (best_sol - newsol)
                        + (2.0 * rng.random(n_var) - 1.0) * (trial_pop[r] - newsol)
                    )
                else:
                    cond = int(rng.integers(1, 4))
                    if cond == 1:
                        sign = -1.0 if rng.integers(0, 2) == 0 else 1.0
                        newsol = best_centroid + sign * (upper - lower) * rng.random(n_var)
                    elif cond == 2:
                        r = int(rng.integers(0, n_pop))
                        while r == i and n_pop > 1:
                            r = int(rng.integers(0, n_pop))
                        newsol = (
                            newsol
                            + (2.0 * rng.random(n_var) - 1.0) * (best_sol - newsol)
                            + (2.0 * rng.random(n_var) - 1.0) * (trial_pop[r] - newsol)
                        )
                    else:
                        temp = upper + lower - trial_pop[i]
                        newsol = temp + rng.random() * (best_sol - temp) + rng.random() * (best_centroid - temp)

            newsol = simple_bounds_vec(newsol, lower, upper)
            key = tuple(round(float(v), 6) for v in newsol.tolist())
            if key not in cache:
                cache[key] = evaluate_candidate(tuple(newsol.tolist()), df, scenarios, params)
            new_obj, _ = cache[key]
            new_obj = np.array(new_obj, dtype=float)

            trial_pop[i] = newsol
            trial_obj[i] = new_obj

            if dominates(new_obj, best_cost):
                best_sol = newsol.copy()
                best_cost = new_obj.copy()
            elif (not dominates(best_cost, new_obj)) and rng.random() < 0.5:
                best_sol = newsol.copy()
                best_cost = new_obj.copy()

        merged_pop = np.vstack([population, trial_pop])
        merged_obj = np.vstack([objectives, trial_obj])
        population, objectives, _ = environmental_selection(merged_pop, merged_obj, n_pop)

        history.append({
            "generation": it,
            "f1_min": float(np.min(objectives[:, 0])),
            "f2_min": float(np.min(objectives[:, 1])),
            "f3_min": float(np.min(objectives[:, 2])),
        })

    results_df = build_results_df_from_population(
        population, objectives, df, scenarios, params, cache, algorithm_name="MOPWO"
    )
    history_df = pd.DataFrame(history)
    return population, history_df, results_df



def spea2_fitness(objectives: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    objectives = np.asarray(objectives, dtype=float)
    n = len(objectives)
    if n == 0:
        empty = np.array([], dtype=float)
        return empty, empty, empty, empty

    strength = np.zeros(n, dtype=float)
    raw = np.zeros(n, dtype=float)

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if dominates(objectives[i], objectives[j]):
                strength[i] += 1.0

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if dominates(objectives[j], objectives[i]):
                raw[i] += strength[j]

    if n == 1:
        density = np.zeros(1, dtype=float)
    else:
        d = np.sqrt(((objectives[:, None, :] - objectives[None, :, :]) ** 2).sum(axis=2))
        np.fill_diagonal(d, np.inf)
        k = max(1, min(int(np.sqrt(n)), n - 1))
        sigma_k = np.partition(d, kth=k - 1, axis=1)[:, k - 1]
        density = 1.0 / (sigma_k + 2.0)

    fitness = raw + density
    return fitness, strength, raw, density


def _spea2_truncate_archive(population: np.ndarray,
                            objectives: np.ndarray,
                            max_size: int) -> Tuple[np.ndarray, np.ndarray]:
    pop = population.copy()
    obj = objectives.copy()

    while len(pop) > max_size:
        d = np.sqrt(((obj[:, None, :] - obj[None, :, :]) ** 2).sum(axis=2))
        np.fill_diagonal(d, np.inf)
        sorted_d = np.sort(d, axis=1)
        remove_idx = 0
        best_key = tuple(sorted_d[0].tolist())
        for i in range(1, len(pop)):
            cur_key = tuple(sorted_d[i].tolist())
            if cur_key < best_key:
                best_key = cur_key
                remove_idx = i
        pop = np.delete(pop, remove_idx, axis=0)
        obj = np.delete(obj, remove_idx, axis=0)

    return pop, obj


def spea2_environmental_selection(population: np.ndarray,
                                  objectives: np.ndarray,
                                  pop_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(population) == 0:
        return population.copy(), objectives.copy(), np.array([], dtype=float)

    fitness, _, _, _ = spea2_fitness(objectives)
    archive_idx = np.where(fitness < 1.0)[0]

    if len(archive_idx) == pop_size:
        return population[archive_idx].copy(), objectives[archive_idx].copy(), fitness[archive_idx].copy()

    if len(archive_idx) > pop_size:
        archive_pop, archive_obj = _spea2_truncate_archive(
            population[archive_idx], objectives[archive_idx], pop_size
        )
        archive_fit, _, _, _ = spea2_fitness(archive_obj)
        return archive_pop, archive_obj, archive_fit

    selected: List[int] = [int(i) for i in archive_idx.tolist()]
    order = np.argsort(fitness)
    for idx in order:
        idx = int(idx)
        if idx not in selected:
            selected.append(idx)
        if len(selected) >= pop_size:
            break

    selected_idx = np.array(selected[:pop_size], dtype=int)
    return population[selected_idx].copy(), objectives[selected_idx].copy(), fitness[selected_idx].copy()


def spea2_tournament_select(fitness: np.ndarray,
                            objectives: np.ndarray,
                            rng: random.Random) -> int:
    i, j = rng.randrange(len(fitness)), rng.randrange(len(fitness))
    if fitness[i] < fitness[j]:
        return i
    if fitness[j] < fitness[i]:
        return j
    if dominates(objectives[i], objectives[j]):
        return i
    if dominates(objectives[j], objectives[i]):
        return j
    return i if rng.random() < 0.5 else j


def run_spea2(df: pd.DataFrame,
              scenarios: List[Dict[str, Any]],
              params: Dict[str, float],
              bounds: Dict[str, Tuple[float, float]],
              spea2_cfg: Dict[str, Any]) -> Tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    seed = int(spea2_cfg.get("seed", 42))
    rng_py = random.Random(seed)
    rng = np.random.default_rng(seed)

    lower = np.array([bounds["pv_kw"][0], bounds["bess_kwh"][0], bounds["bess_kw"][0]], dtype=float)
    upper = np.array([bounds["pv_kw"][1], bounds["bess_kwh"][1], bounds["bess_kw"][1]], dtype=float)

    n_pop = int(spea2_cfg.get("population_size", 60))
    n_gen = int(spea2_cfg.get("n_generations", 30))
    crossover_prob = float(spea2_cfg.get("crossover_prob", 0.90))
    mutation_prob = float(spea2_cfg.get("mutation_prob", 0.20))
    sbx_eta = float(spea2_cfg.get("sbx_eta", 20.0))
    poly_eta = float(spea2_cfg.get("poly_eta", 20.0))

    population = lower + (upper - lower) * rng.random((n_pop, len(lower)))
    cache: Dict[Tuple[float, float, float], Tuple[Tuple[float, float, float], Dict[str, Any]]] = {}
    objectives, _ = evaluate_population(population, df, scenarios, params, cache)
    population, objectives, fitness = spea2_environmental_selection(population, objectives, n_pop)

    history = []
    for gen in range(1, n_gen + 1):
        fitness, _, _, _ = spea2_fitness(objectives)
        offspring = []
        while len(offspring) < n_pop:
            i1 = spea2_tournament_select(fitness, objectives, rng_py)
            i2 = spea2_tournament_select(fitness, objectives, rng_py)
            p1 = population[i1]
            p2 = population[i2]

            if rng_py.random() < crossover_prob:
                c1, c2 = sbx_crossover(p1, p2, lower, upper, sbx_eta, rng_py)
            else:
                c1, c2 = p1.copy(), p2.copy()

            c1 = polynomial_mutation(c1, lower, upper, poly_eta, mutation_prob / len(lower), rng_py)
            c2 = polynomial_mutation(c2, lower, upper, poly_eta, mutation_prob / len(lower), rng_py)
            offspring.append(c1)
            if len(offspring) < n_pop:
                offspring.append(c2)

        offspring = np.asarray(offspring, dtype=float)
        offspring_obj, _ = evaluate_population(offspring, df, scenarios, params, cache)

        merged_pop = np.vstack([population, offspring])
        merged_obj = np.vstack([objectives, offspring_obj])

        population, objectives, fitness = spea2_environmental_selection(merged_pop, merged_obj, n_pop)

        history.append({
            "generation": gen,
            "f1_min": float(np.min(objectives[:, 0])),
            "f2_min": float(np.min(objectives[:, 1])),
            "f3_min": float(np.min(objectives[:, 2])),
        })

    results_df = build_results_df_from_population(
        population, objectives, df, scenarios, params, cache, algorithm_name="SPEA2"
    )
    history_df = pd.DataFrame(history)
    return population, history_df, results_df


def run_gde3(df: pd.DataFrame,
             scenarios: List[Dict[str, Any]],
             params: Dict[str, float],
             bounds: Dict[str, Tuple[float, float]],
             gde3_cfg: Dict[str, Any]) -> Tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    seed = int(gde3_cfg.get("seed", 42))
    rng = np.random.default_rng(seed)

    lower = np.array([bounds["pv_kw"][0], bounds["bess_kwh"][0], bounds["bess_kw"][0]], dtype=float)
    upper = np.array([bounds["pv_kw"][1], bounds["bess_kwh"][1], bounds["bess_kw"][1]], dtype=float)
    n_var = len(lower)
    n_pop = int(gde3_cfg.get("population_size", 60))
    n_gen = int(gde3_cfg.get("n_generations", 30))
    F_de = float(gde3_cfg.get("de_scale", 0.5))
    CR = float(gde3_cfg.get("crossover_rate", 0.9))
    mutation_prob = float(gde3_cfg.get("mutation_prob", 0.10))
    poly_eta = float(gde3_cfg.get("poly_eta", 20.0))

    population = lower + (upper - lower) * rng.random((n_pop, n_var))
    cache: Dict[Tuple[float, float, float], Tuple[Tuple[float, float, float], Dict[str, Any]]] = {}
    objectives, _ = evaluate_population(population, df, scenarios, params, cache)

    history = []
    for gen in range(1, n_gen + 1):
        candidates_pop: List[np.ndarray] = []
        candidates_obj: List[np.ndarray] = []

        for i in range(n_pop):
            pool = np.delete(np.arange(n_pop), i)
            if len(pool) < 3:
                pool = np.arange(n_pop)
            r = rng.choice(pool, size=3, replace=False)
            donor = population[r[0]] + F_de * (population[r[1]] - population[r[2]])
            donor = simple_bounds_vec(donor, lower, upper)
            child = _binomial_crossover(population[i], donor, CR, rng)
            child = polynomial_mutation(
                child,
                lower,
                upper,
                poly_eta,
                mutation_prob / n_var,
                random.Random(int(rng.integers(0, 10_000_000))),
            )
            child = simple_bounds_vec(child, lower, upper)

            key = tuple(round(float(v), 6) for v in child.tolist())
            if key not in cache:
                cache[key] = evaluate_candidate(tuple(child.tolist()), df, scenarios, params)
            child_obj, _ = cache[key]
            child_obj = np.array(child_obj, dtype=float)
            target_obj = objectives[i]

            if dominates(child_obj, target_obj):
                candidates_pop.append(child.copy())
                candidates_obj.append(child_obj.copy())
            elif dominates(target_obj, child_obj):
                candidates_pop.append(population[i].copy())
                candidates_obj.append(target_obj.copy())
            else:
                candidates_pop.append(population[i].copy())
                candidates_obj.append(target_obj.copy())
                candidates_pop.append(child.copy())
                candidates_obj.append(child_obj.copy())

        merged_pop = np.asarray(candidates_pop, dtype=float)
        merged_obj = np.asarray(candidates_obj, dtype=float)
        population, objectives, _ = environmental_selection(merged_pop, merged_obj, n_pop)

        history.append({
            "generation": gen,
            "f1_min": float(np.min(objectives[:, 0])),
            "f2_min": float(np.min(objectives[:, 1])),
            "f3_min": float(np.min(objectives[:, 2])),
        })

    results_df = build_results_df_from_population(
        population, objectives, df, scenarios, params, cache, algorithm_name="GDE3"
    )
    history_df = pd.DataFrame(history)
    return population, history_df, results_df




def approximate_hypervolume_normalized(points: np.ndarray,
                                       ref_point: Optional[np.ndarray] = None,
                                       n_samples: int = 20000,
                                       seed: int = 42) -> float:
    points = np.asarray(points, dtype=float)
    if points.size == 0:
        return 0.0
    m = points.shape[1]
    if ref_point is None:
        ref_point = np.ones(m, dtype=float) * 1.1
    ref_point = np.asarray(ref_point, dtype=float)

    rng = np.random.default_rng(seed)
    samples = rng.random((n_samples, m)) * ref_point
    dominated = np.any(np.all(points[:, None, :] <= samples[None, :, :], axis=2), axis=0)
    return float(dominated.mean() * np.prod(ref_point))


def spacing_metric(points: np.ndarray) -> float:
    points = np.asarray(points, dtype=float)
    if len(points) <= 2:
        return 0.0
    d = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(d, np.inf)
    nearest = np.min(d, axis=1)
    return float(np.std(nearest))


def igd_like(front_points: np.ndarray,
             reference_points: np.ndarray) -> float:
    front_points = np.asarray(front_points, dtype=float)
    reference_points = np.asarray(reference_points, dtype=float)
    if len(front_points) == 0 or len(reference_points) == 0:
        return np.inf
    d = np.sqrt(((reference_points[:, None, :] - front_points[None, :, :]) ** 2).sum(axis=2))
    return float(np.mean(np.min(d, axis=1)))


def compare_algorithm_results(results_by_algorithm: Dict[str, pd.DataFrame],
                              runtime_by_algorithm: Optional[Dict[str, float]] = None,
                              hv_samples: int = 20000,
                              seed: int = 42) -> pd.DataFrame:
    runtime_by_algorithm = runtime_by_algorithm or {}

    all_fronts = []
    for name, df_algo in results_by_algorithm.items():
        if df_algo is None or df_algo.empty:
            continue
        objective_cols = get_objective_columns(df_algo)
        tmp = df_algo[objective_cols].copy()
        tmp["algorithm"] = name
        all_fronts.append(tmp)
    if not all_fronts:
        return pd.DataFrame()

    union_df = pd.concat(all_fronts, ignore_index=True)
    objective_cols = get_objective_columns(union_df)
    union_obj = union_df[objective_cols].to_numpy(dtype=float)
    _, union_nd_obj = get_first_front(union_obj.copy(), union_obj.copy())
    global_min = union_nd_obj.min(axis=0)
    global_max = union_nd_obj.max(axis=0)
    denom = np.where(global_max - global_min < 1e-12, 1.0, global_max - global_min)

    summary_rows = []
    for name, df_algo in results_by_algorithm.items():
        if df_algo is None or df_algo.empty:
            summary_rows.append({
                "algorithm": name,
                "pareto_size": 0,
                "runtime_sec": float(runtime_by_algorithm.get(name, np.nan)),
                "best_f1": np.nan,
                "best_f2": np.nan,
                "best_f3": np.nan,
                "hypervolume_approx": 0.0,
                "igd_like": np.inf,
                "spacing": np.inf,
                "mean_ideal_distance": np.inf,
            })
            continue

        obj = df_algo[get_objective_columns(df_algo)].to_numpy(dtype=float)
        norm_obj = (obj - global_min) / denom
        norm_ref = (union_nd_obj - global_min) / denom
        hv = approximate_hypervolume_normalized(norm_obj, ref_point=np.ones(3) * 1.1, n_samples=hv_samples, seed=seed)
        igd_v = igd_like(norm_obj, norm_ref)
        spacing_v = spacing_metric(norm_obj)
        mean_ideal = float(np.mean(np.sqrt(np.sum(norm_obj ** 2, axis=1))))

        summary_rows.append({
            "algorithm": name,
            "pareto_size": int(len(df_algo)),
            "runtime_sec": float(runtime_by_algorithm.get(name, np.nan)),
            "best_f1": float(np.min(obj[:, 0])),
            "best_f2": float(np.min(obj[:, 1])),
            "best_f3": float(np.min(obj[:, 2])),
            "hypervolume_approx": hv,
            "igd_like": igd_v,
            "spacing": spacing_v,
            "mean_ideal_distance": mean_ideal,
        })

    summary = pd.DataFrame(summary_rows)
    if summary.empty:
        return summary

    summary["rank_hv"] = summary["hypervolume_approx"].rank(ascending=False, method="dense")
    summary["rank_igd"] = summary["igd_like"].rank(ascending=True, method="dense")
    summary["rank_spacing"] = summary["spacing"].rank(ascending=True, method="dense")
    summary["rank_mean_ideal"] = summary["mean_ideal_distance"].rank(ascending=True, method="dense")
    summary["rank_runtime"] = summary["runtime_sec"].rank(ascending=True, method="dense")
    summary["overall_score"] = (
        summary["rank_hv"] * 0.35
        + summary["rank_igd"] * 0.25
        + summary["rank_spacing"] * 0.15
        + summary["rank_mean_ideal"] * 0.15
        + summary["rank_runtime"] * 0.10
    )
    summary = summary.sort_values(["overall_score", "rank_hv", "rank_igd", "runtime_sec"]).reset_index(drop=True)
    return summary


def build_global_pareto_front(results_by_algorithm: Union[Dict[str, pd.DataFrame], pd.DataFrame]) -> pd.DataFrame:
    """Build a non-dominated Pareto front from one result table or many algorithm result tables."""
    if isinstance(results_by_algorithm, pd.DataFrame):
        if results_by_algorithm.empty:
            return pd.DataFrame()
        all_results = results_by_algorithm.copy()
    else:
        frames = []
        for algorithm_name, result_df in results_by_algorithm.items():
            if result_df is None or result_df.empty:
                continue
            tmp = result_df.copy()
            if "algorithm" not in tmp.columns:
                tmp["algorithm"] = algorithm_name
            frames.append(tmp)
        if not frames:
            return pd.DataFrame()
        all_results = pd.concat(frames, ignore_index=True)

    objective_cols = get_objective_columns(all_results)
    missing = [col for col in objective_cols if col not in all_results.columns]
    if missing:
        raise KeyError(f"Pareto front cannot be built. Missing objective columns: {missing}")

    clean = all_results.dropna(subset=objective_cols).copy()
    if clean.empty:
        return pd.DataFrame()

    objectives = clean[objective_cols].to_numpy(dtype=float)
    fronts, _ = fast_non_dominated_sort(objectives)
    if not fronts or len(fronts[0]) == 0:
        return clean.sort_values(by=objective_cols).reset_index(drop=True)

    pareto_df = clean.iloc[np.array(fronts[0], dtype=int)].copy()
    pareto_df = (
        pareto_df
        .drop_duplicates()
        .sort_values(by=objective_cols)
        .reset_index(drop=True)
    )
    if "pareto_front" in pareto_df.columns:
        pareto_df["pareto_front"] = 1
    else:
        pareto_df.insert(0, "pareto_front", 1)
    return pareto_df


def save_pareto_front_outputs(results_by_algorithm: Union[Dict[str, pd.DataFrame], pd.DataFrame],
                              output_dir: Union[str, Path],
                              prefix: str = "pareto",
                              include_algorithm_fronts: bool = True) -> Dict[str, str]:
    """Save Pareto front CSV outputs and return the written file paths."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    written: Dict[str, str] = {}

    if isinstance(results_by_algorithm, pd.DataFrame):
        pareto_df = build_global_pareto_front(results_by_algorithm)
        file_path = output_path / f"{prefix}_front.csv"
        pareto_df.to_csv(file_path, index=False)
        written["pareto_front"] = str(file_path)
        return written

    if include_algorithm_fronts:
        for algorithm_name, result_df in results_by_algorithm.items():
            if result_df is None or result_df.empty:
                continue
            algo_front = build_global_pareto_front(result_df)
            file_path = output_path / f"{prefix}_{algorithm_name}.csv"
            algo_front.to_csv(file_path, index=False)
            written[f"pareto_{algorithm_name}"] = str(file_path)

    global_front = build_global_pareto_front(results_by_algorithm)
    global_path = output_path / f"{prefix}_front_all_algorithms.csv"
    global_front.to_csv(global_path, index=False)
    written["pareto_front_all_algorithms"] = str(global_path)
    return written


def build_algorithm_comparison_prompt(summary_df: pd.DataFrame,
                                      proposed_algorithm: str = "MOPWO") -> str:
    if summary_df.empty:
        return "No benchmark results are available yet."

    leader = str(summary_df.iloc[0]["algorithm"])
    if proposed_algorithm in summary_df["algorithm"].tolist():
        row = summary_df.loc[summary_df["algorithm"] == proposed_algorithm].iloc[0]
        if leader == proposed_algorithm:
            return (
                f"Treat {proposed_algorithm} as the proposed algorithm. "
                f"Explain that it achieved the best overall benchmark ranking in this case study, "
                f"supported by hypervolume, IGD-like distance, spacing, and runtime. "
                f"Then compare it against the remaining algorithms using the summary table."
            )
        return (
            f"Treat {proposed_algorithm} as the proposed algorithm, but do not claim it is the best without evidence. "
            f"State that {leader} ranked first under the current benchmark settings, while {proposed_algorithm} remained "
            f"competitive if its hypervolume, IGD-like distance, or runtime were close. "
            f"Use the summary table to justify every comparison."
        )

    return (
        f"The benchmark leader is {leader}. Use the summary table to explain why it ranked first. "
        f"Avoid claiming any other algorithm is superior without metric support."
    )


def run_selected_algorithm(algorithm_name: str,
                           df: pd.DataFrame,
                           scenarios: List[Dict[str, Any]],
                           params: Dict[str, float],
                           bounds: Dict[str, Tuple[float, float]],
                           cfg: Dict[str, Any]) -> Tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    name = algorithm_name.strip().upper()
    if name in {"NSGA2", "NSGA-II"}:
        return run_nsga2(df, scenarios, params, bounds, cfg)
    if name == "MOPSO":
        return run_mopso(df, scenarios, params, bounds, cfg)
    if name in {"MOEAD", "MOEA/D"}:
        return run_moead(df, scenarios, params, bounds, cfg)
    if name == "MOPWO":
        return run_mopwo(df, scenarios, params, bounds, cfg)
    if name == "SPEA2":
        return run_spea2(df, scenarios, params, bounds, cfg)
    if name == "GDE3":
        return run_gde3(df, scenarios, params, bounds, cfg)
    raise ValueError(f"Unsupported algorithm: {algorithm_name}")


BENCHMARK_REPORTING_NOTE = (
    "Report the full enabled algorithm set and all benchmark metrics. "
    "Do not omit stronger baselines after seeing the results. "
    "If a subset is used for debugging or ablation, label it clearly as a subset run."
)


def run_multi_algorithm_benchmark(df: pd.DataFrame,
                                  scenarios: List[Dict[str, Any]],
                                  params: Dict[str, float],
                                  bounds: Dict[str, Tuple[float, float]],
                                  algorithm_cfgs: Dict[str, Dict[str, Any]],
                                  algorithms: Optional[List[str]] = None,
                                  hv_samples: int = 12000) -> Dict[str, Any]:
    algorithms = algorithms or list(algorithm_cfgs.keys())
    populations = {}
    histories = {}
    results = {}
    runtimes = {}

    for algo in algorithms:
        cfg = dict(algorithm_cfgs.get(algo, {}))
        t0 = time.perf_counter()
        pop, hist_df, res_df = run_selected_algorithm(algo, df, scenarios, params, bounds, cfg)
        runtimes[algo] = float(time.perf_counter() - t0)
        if hist_df is not None and not hist_df.empty and "algorithm" not in hist_df.columns:
            hist_df = hist_df.copy()
            hist_df["algorithm"] = algo
        if res_df is not None and not res_df.empty and "algorithm" not in res_df.columns:
            res_df = res_df.copy()
            res_df["algorithm"] = algo
        populations[algo] = pop
        histories[algo] = hist_df
        results[algo] = res_df

    summary_df = compare_algorithm_results(results, runtime_by_algorithm=runtimes, hv_samples=hv_samples, seed=42)
    pareto_front_df = build_global_pareto_front(results)
    prompt_text = build_algorithm_comparison_prompt(summary_df, proposed_algorithm="MOPWO")

    return {
        "populations": populations,
        "histories": histories,
        "results": results,
        "pareto_front": pareto_front_df,
        "summary": summary_df,
        "runtimes": runtimes,
        "comparison_prompt": prompt_text,
        "symbol_table": build_full_symbol_table(),
        "objective_columns": list(OBJECTIVE_COLUMNS),
        "enabled_algorithms": list(algorithms),
        "reporting_note": BENCHMARK_REPORTING_NOTE,
    }


DEFAULT_MULTI_ALGO_CFGS = {
    "MOPWO": {
        "seed": 42,
        "population_size": 50,
        "n_generations": 20,
        "number_centroid": 3,
        "levy_beta": 1.5,
    },
    "NSGA2": {
        "seed": 42,
        "population_size": 50,
        "n_generations": 20,
        "crossover_prob": 0.90,
        "mutation_prob": 0.20,
        "sbx_eta": 20.0,
        "poly_eta": 20.0,
    },
    "MOPSO": {
        "seed": 42,
        "population_size": 50,
        "n_generations": 20,
        "archive_size": 50,
        "inertia_weight": 0.72,
        "c1": 1.6,
        "c2": 1.6,
        "velocity_clamp_frac": 0.20,
    },
    "MOEAD": {
        "seed": 42,
        "population_size": 50,
        "n_generations": 20,
        "neighborhood_size": 12,
        "delta": 0.9,
        "de_scale": 0.5,
        "crossover_rate": 0.9,
        "mutation_prob": 0.15,
        "poly_eta": 20.0,
    },
    "SPEA2": {
        "seed": 42,
        "population_size": 50,
        "n_generations": 20,
        "crossover_prob": 0.90,
        "mutation_prob": 0.20,
        "sbx_eta": 20.0,
        "poly_eta": 20.0,
    },
    "GDE3": {
        "seed": 42,
        "population_size": 50,
        "n_generations": 20,
        "de_scale": 0.5,
        "crossover_rate": 0.9,
        "mutation_prob": 0.10,
        "poly_eta": 20.0,
    },
}


def assess_practical_meaning(results_df: pd.DataFrame,
                             lpsp_threshold: float = 0.05) -> pd.DataFrame:
    if results_df is None or results_df.empty:
        return pd.DataFrame()

    out = []
    df = results_df.copy()
    lpsp_col = get_lpsp_metric_column(df)
    best_cost = df.loc[df["f1_cost_usd_per_year"].idxmin()]
    if lpsp_col is not None:
        feasible = df[df[lpsp_col] <= lpsp_threshold].copy()
        zero_lpsp = df[df[lpsp_col] <= 1e-9].copy()
    else:
        feasible = pd.DataFrame()
        zero_lpsp = pd.DataFrame()

    out.append({
        "case": "lowest_cost",
        "X_pv_kw": float(best_cost["X_pv_kw"]),
        "E_b_kwh": float(best_cost["E_b_kwh"]),
        "P_b_kw": float(best_cost["P_b_kw"]),
        "f1_cost_usd_per_year": float(best_cost["f1_cost_usd_per_year"]),
        "f2_emissions_kg_per_year": float(best_cost["f2_emissions_kg_per_year"]),
        F3_OBJECTIVE_COLUMN: float(best_cost[F3_OBJECTIVE_COLUMN]),
        LPSP_METRIC_COLUMN: float(best_cost.get(LPSP_METRIC_COLUMN, np.nan)),
        "practical_note": "Research reference only if LPSP is high. Not a deployment design when outage survivability matters.",
    })

    if not feasible.empty:
        row = feasible.loc[feasible["f1_cost_usd_per_year"].idxmin()]
        out.append({
            "case": f"lowest_cost_with_lpsp_metric_le_{lpsp_threshold}",
            "X_pv_kw": float(row["X_pv_kw"]),
            "E_b_kwh": float(row["E_b_kwh"]),
            "P_b_kw": float(row["P_b_kw"]),
            "f1_cost_usd_per_year": float(row["f1_cost_usd_per_year"]),
            "f2_emissions_kg_per_year": float(row["f2_emissions_kg_per_year"]),
            F3_OBJECTIVE_COLUMN: float(row[F3_OBJECTIVE_COLUMN]),
            LPSP_METRIC_COLUMN: float(row.get(LPSP_METRIC_COLUMN, np.nan)),
            "practical_note": "Most practical starting point when a non-zero but small outage tolerance is acceptable.",
        })

    if not zero_lpsp.empty:
        row = zero_lpsp.loc[zero_lpsp["f1_cost_usd_per_year"].idxmin()]
        out.append({
            "case": "lowest_cost_with_zero_lpsp",
            "X_pv_kw": float(row["X_pv_kw"]),
            "E_b_kwh": float(row["E_b_kwh"]),
            "P_b_kw": float(row["P_b_kw"]),
            "f1_cost_usd_per_year": float(row["f1_cost_usd_per_year"]),
            "f2_emissions_kg_per_year": float(row["f2_emissions_kg_per_year"]),
            F3_OBJECTIVE_COLUMN: float(row[F3_OBJECTIVE_COLUMN]),
            LPSP_METRIC_COLUMN: float(row.get(LPSP_METRIC_COLUMN, np.nan)),
            "practical_note": "Suitable when the islanded service target is strict, but it may oversize storage if outage scenarios are conservative.",
        })

    return pd.DataFrame(out)


def plot_algorithm_benchmark(summary_df: pd.DataFrame) -> None:
    if summary_df is None or summary_df.empty:
        print("No summary results to plot.")
        return

    plt.figure(figsize=(10, 4))
    plt.plot(summary_df["algorithm"], summary_df["hypervolume_approx"], marker="o")
    plt.title("Approximate hypervolume by algorithm")
    plt.ylabel("HV")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 4))
    plt.plot(summary_df["algorithm"], summary_df["igd_like"], marker="o")
    plt.title("IGD-like metric by algorithm")
    plt.ylabel("IGD*")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 4))
    plt.plot(summary_df["algorithm"], summary_df["runtime_sec"], marker="o")
    plt.title("Runtime by algorithm")
    plt.ylabel("seconds")
    plt.tight_layout()
    plt.show()



# ---------------------------------------------------------------------------
# Fair-strengthened MOPWO variant
# ---------------------------------------------------------------------------

def _mopwo_unique_rows(population: np.ndarray,
                       objectives: np.ndarray,
                       decimals: int = 6) -> Tuple[np.ndarray, np.ndarray]:
    if len(population) == 0:
        return population.copy(), objectives.copy()
    rounded = np.round(np.asarray(population, dtype=float), decimals=decimals)
    _, idx = np.unique(rounded, axis=0, return_index=True)
    idx = np.sort(idx)
    return population[idx].copy(), objectives[idx].copy()


def _mopwo_update_archive(archive_pop: Optional[np.ndarray],
                          archive_obj: Optional[np.ndarray],
                          cand_pop: np.ndarray,
                          cand_obj: np.ndarray,
                          archive_size: int) -> Tuple[np.ndarray, np.ndarray]:
    if archive_pop is None or archive_obj is None or len(archive_pop) == 0:
        merged_pop = cand_pop.copy()
        merged_obj = cand_obj.copy()
    else:
        merged_pop = np.vstack([archive_pop, cand_pop])
        merged_obj = np.vstack([archive_obj, cand_obj])

    merged_pop, merged_obj = _mopwo_unique_rows(merged_pop, merged_obj, decimals=6)
    nd_pop, nd_obj = get_first_front(merged_pop, merged_obj)
    nd_pop, nd_obj = _mopwo_unique_rows(nd_pop, nd_obj, decimals=6)

    if len(nd_pop) > archive_size:
        nd_pop, nd_obj = truncate_front_by_crowding(nd_pop, nd_obj, archive_size)
    return nd_pop, nd_obj


def _mopwo_archive_leaders(archive_pop: np.ndarray,
                           archive_obj: np.ndarray,
                           rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(archive_pop) == 0:
        raise ValueError("Archive must be non-empty.")

    obj = np.asarray(archive_obj, dtype=float)
    min_v = obj.min(axis=0)
    max_v = obj.max(axis=0)
    denom = np.where(max_v - min_v < 1e-12, 1.0, max_v - min_v)
    norm_obj = (obj - min_v) / denom

    ideal_idx = int(np.argmin(norm_obj.sum(axis=1)))

    cd = crowding_distance(obj, list(range(len(obj))))
    if np.any(np.isfinite(cd)):
        finite_max = float(np.max(cd[np.isfinite(cd)]))
        cd = np.where(np.isfinite(cd), cd, finite_max + 1.0)
        probs = cd / np.sum(cd)
    else:
        probs = np.ones(len(obj), dtype=float) / float(len(obj))

    diverse_idx = int(rng.choice(np.arange(len(obj)), p=probs))
    extreme_dim = int(rng.integers(0, obj.shape[1]))
    extreme_idx = int(np.argmin(obj[:, extreme_dim]))

    return archive_pop[ideal_idx].copy(), archive_pop[diverse_idx].copy(), archive_pop[extreme_idx].copy()


def _mopwo_apply_polynomial_mutation(x: np.ndarray,
                                     lower: np.ndarray,
                                     upper: np.ndarray,
                                     eta: float,
                                     mutation_prob: float,
                                     rng: np.random.Generator) -> np.ndarray:
    py_rng = random.Random(int(rng.integers(0, 1_000_000_000)))
    out = polynomial_mutation(x.copy(), lower, upper, eta, mutation_prob, py_rng)
    return simple_bounds_vec(out, lower, upper)


def run_mopwo(df: pd.DataFrame,
              scenarios: List[Dict[str, Any]],
              params: Dict[str, float],
              bounds: Dict[str, Tuple[float, float]],
              pwo_cfg: Dict[str, Any]) -> Tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """
    Strengthened but still fair MOPWO.

    Main changes relative to the baseline version:
    1. external non-dominated archive
    2. archive-guided leader selection for convergence and diversity
    3. hybrid initialization for better early coverage
    4. differential perturbation plus Levy steps
    5. adaptive mutation and elite archive injection
    6. final Pareto set exported from the archive instead of the last population only
    """
    rng = np.random.default_rng(int(pwo_cfg.get("seed", 42)))
    lower = np.array([bounds["pv_kw"][0], bounds["bess_kwh"][0], bounds["bess_kw"][0]], dtype=float)
    upper = np.array([bounds["pv_kw"][1], bounds["bess_kwh"][1], bounds["bess_kw"][1]], dtype=float)
    n_var = len(lower)

    max_it = int(pwo_cfg.get("n_generations", 30))
    n_pop = int(pwo_cfg.get("population_size", 60))
    base_centroid = int(pwo_cfg.get("number_centroid", 3))
    levy_beta = float(pwo_cfg.get("levy_beta", 1.5))
    archive_size = int(pwo_cfg.get("archive_size", max(2 * n_pop, 100)))
    init_random_frac = float(pwo_cfg.get("init_random_frac", 0.35))
    de_prob = float(pwo_cfg.get("de_prob", 0.30))
    levy_prob = float(pwo_cfg.get("levy_prob", 0.18))
    opposition_prob = float(pwo_cfg.get("opposition_prob", 0.08))
    local_refine_prob = float(pwo_cfg.get("local_refine_prob", 0.18))
    poly_eta = float(pwo_cfg.get("poly_eta", 20.0))
    mutation_prob = float(pwo_cfg.get("mutation_prob", 0.18))
    elite_injection = int(pwo_cfg.get("elite_injection", max(2, n_pop // 10)))
    de_scale = float(pwo_cfg.get("de_scale", 0.45))
    jitter_frac = float(pwo_cfg.get("jitter_frac", 0.08))

    n_log = max(2, int(round(n_pop * (1.0 - init_random_frac))))
    pop_log = logistic_initialization(n_log, lower, upper, seed=int(pwo_cfg.get("seed", 42)))
    pop_rand = lower + rng.random((max(0, n_pop - n_log), n_var)) * (upper - lower)
    anchor_points = np.array([
        lower,
        upper,
        0.5 * (lower + upper),
        np.array([upper[0], lower[1], lower[2]], dtype=float),
        np.array([lower[0], upper[1], upper[2]], dtype=float),
    ], dtype=float)

    population = np.vstack([pop_log, pop_rand, anchor_points])
    population = population[:n_pop].copy()

    cache: Dict[Tuple[float, float, float], Tuple[Tuple[float, float, float], Dict[str, Any]]] = {}
    objectives, _ = evaluate_population(population, df, scenarios, params, cache)
    population, objectives, _ = environmental_selection(population, objectives, n_pop)

    archive_pop, archive_obj = _mopwo_update_archive(None, None, population, objectives, archive_size)

    history = []
    for it in range(1, max_it + 1):
        phase = float(it) / float(max_it)
        explore = 1.0 - phase
        adaptive_mut = max(0.04, mutation_prob * explore + 0.04)
        adaptive_k = int(min(max(base_centroid, 3), base_centroid + round(3 * explore)))

        centroid_source = population if len(archive_pop) == 0 else np.vstack([population, archive_pop])
        centroids = _kmeans_centroids(
            centroid_source,
            k=adaptive_k,
            seed=int(rng.integers(0, 10_000_000)),
        )

        if len(archive_pop) > 0:
            leader_best, leader_div, leader_ext = _mopwo_archive_leaders(archive_pop, archive_obj, rng)
        else:
            idx = int(rng.integers(0, len(population)))
            leader_best = population[idx].copy()
            leader_div = population[idx].copy()
            leader_ext = population[idx].copy()

        offspring: List[np.ndarray] = []

        if len(archive_pop) > 0:
            archive_leaders = [leader_best, leader_div, leader_ext]
            for seed_point in archive_leaders[:elite_injection]:
                jitter = rng.normal(
                    0.0,
                    jitter_frac * explore + 0.01,
                    size=n_var,
                ) * (upper - lower)
                child = simple_bounds_vec(seed_point + jitter, lower, upper)
                child = _mopwo_apply_polynomial_mutation(
                    child,
                    lower,
                    upper,
                    poly_eta,
                    adaptive_mut / n_var,
                    rng,
                )
                offspring.append(child)
                if len(offspring) >= n_pop:
                    break

        union_pop = population if len(archive_pop) == 0 else np.vstack([population, archive_pop])

        while len(offspring) < n_pop:
            parent = population[len(offspring) % len(population)].copy()
            centroid = centroids[int(rng.integers(0, len(centroids)))].copy()
            move_draw = float(rng.random())

            if move_draw < de_prob and len(union_pop) >= 3:
                idx = rng.choice(len(union_pop), size=3, replace=False)
                a = union_pop[int(idx[0])]
                b = union_pop[int(idx[1])]
                c = union_pop[int(idx[2])]
                F_cur = de_scale + 0.25 * explore * float(rng.random())
                child = leader_best + F_cur * (b - c) + 0.35 * phase * (a - parent)

            elif move_draw < de_prob + levy_prob:
                step = levy_flight_vec(n_var, beta=levy_beta + 0.3 * explore, rng=rng)
                scale = (0.10 + 0.15 * explore) * (upper - lower)
                child = leader_div + step * scale + 0.25 * phase * (leader_best - parent)

            elif move_draw < de_prob + levy_prob + opposition_prob:
                reflected = lower + upper - parent
                child = reflected + float(rng.random()) * (leader_div - reflected) + float(rng.random()) * (centroid - reflected)

            elif move_draw < de_prob + levy_prob + opposition_prob + local_refine_prob:
                child = (
                    parent
                    + rng.random(n_var) * (leader_best - parent)
                    + 0.50 * rng.random(n_var) * (centroid - parent)
                    + 0.25 * rng.random(n_var) * (leader_div - parent)
                )

            else:
                child = (
                    parent
                    + rng.random(n_var) * (leader_best - parent)
                    + rng.random(n_var) * (leader_div - parent)
                    + 0.35 * explore * rng.random(n_var) * (centroid - parent)
                )

            child = simple_bounds_vec(child, lower, upper)
            child = _mopwo_apply_polynomial_mutation(
                child,
                lower,
                upper,
                poly_eta,
                adaptive_mut / n_var,
                rng,
            )
            offspring.append(child)

        offspring_arr = np.asarray(offspring[:n_pop], dtype=float)
        offspring_obj, _ = evaluate_population(offspring_arr, df, scenarios, params, cache)

        archive_pop, archive_obj = _mopwo_update_archive(
            archive_pop,
            archive_obj,
            offspring_arr,
            offspring_obj,
            archive_size,
        )

        if len(archive_pop) > 0:
            if len(archive_pop) > n_pop:
                archive_sample_pop, archive_sample_obj = truncate_front_by_crowding(
                    archive_pop,
                    archive_obj,
                    n_pop,
                )
            else:
                archive_sample_pop, archive_sample_obj = archive_pop.copy(), archive_obj.copy()

            merged_pop = np.vstack([population, offspring_arr, archive_sample_pop])
            merged_obj = np.vstack([objectives, offspring_obj, archive_sample_obj])
        else:
            merged_pop = np.vstack([population, offspring_arr])
            merged_obj = np.vstack([objectives, offspring_obj])

        population, objectives, _ = environmental_selection(merged_pop, merged_obj, n_pop)
        archive_pop, archive_obj = _mopwo_update_archive(
            archive_pop,
            archive_obj,
            population,
            objectives,
            archive_size,
        )

        source_obj = archive_obj if len(archive_obj) > 0 else objectives
        history.append({
            "generation": it,
            "f1_min": float(np.min(source_obj[:, 0])),
            "f2_min": float(np.min(source_obj[:, 1])),
            "f3_min": float(np.min(source_obj[:, 2])),
        })

    final_pop = archive_pop if len(archive_pop) > 0 else population
    final_obj = archive_obj if len(archive_obj) > 0 else objectives
    results_df = build_results_df_from_population(
        final_pop,
        final_obj,
        df,
        scenarios,
        params,
        cache,
        algorithm_name="MOPWO",
    )
    history_df = pd.DataFrame(history)
    return final_pop, history_df, results_df


DEFAULT_MULTI_ALGO_CFGS["MOPWO"].update({
    "archive_size": 120,
    "init_random_frac": 0.35,
    "de_prob": 0.30,
    "levy_prob": 0.18,
    "opposition_prob": 0.08,
    "local_refine_prob": 0.18,
    "poly_eta": 20.0,
    "mutation_prob": 0.18,
    "elite_injection": 5,
    "de_scale": 0.45,
    "jitter_frac": 0.08,
})



# ---------------------------------------------------------------------------
# Multi-seed benchmark utilities
# ---------------------------------------------------------------------------

def summarize_multi_seed_benchmark(seed_summary_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate per-seed benchmark rows into mean and standard deviation tables.

    Parameters
    ----------
    seed_summary_df : pd.DataFrame
        Output table with one row per algorithm per seed. It should at least
        include columns: algorithm, seed, overall_score, and the benchmark
        metrics returned by compare_algorithm_results.

    Returns
    -------
    pd.DataFrame
        Aggregated summary by algorithm with metric mean and std columns,
        plus seed win counts and a final rank based on mean overall_score.
    """
    if seed_summary_df is None or seed_summary_df.empty:
        return pd.DataFrame()

    df = seed_summary_df.copy()
    if 'algorithm' not in df.columns:
        raise ValueError("seed_summary_df must contain an 'algorithm' column.")
    if 'seed' not in df.columns:
        raise ValueError("seed_summary_df must contain a 'seed' column.")

    numeric_cols = [
        c for c in df.columns
        if c not in {'algorithm', 'seed'} and pd.api.types.is_numeric_dtype(df[c])
    ]

    grouped = df.groupby('algorithm', dropna=False)
    agg_df = grouped[numeric_cols].agg(['mean', 'std'])
    agg_df.columns = [f"{col}_{stat}" for col, stat in agg_df.columns]
    agg_df = agg_df.reset_index()

    # Number of seeds successfully completed for each algorithm.
    seed_counts = grouped['seed'].nunique().reset_index(name='n_seeds_completed')
    agg_df = agg_df.merge(seed_counts, on='algorithm', how='left')

    # Count wins based on minimum overall_score within each seed.
    win_rows = []
    if 'overall_score' in df.columns:
        for seed, sdf in df.groupby('seed'):
            min_score = sdf['overall_score'].min()
            winners = sdf.loc[np.isclose(sdf['overall_score'], min_score), 'algorithm'].tolist()
            for algo in winners:
                win_rows.append({'algorithm': algo, 'seed_win_credit': 1.0 / max(1, len(winners))})
    if win_rows:
        win_df = pd.DataFrame(win_rows).groupby('algorithm', as_index=False)['seed_win_credit'].sum()
        win_df = win_df.rename(columns={'seed_win_credit': 'seed_win_count'})
    else:
        win_df = pd.DataFrame({'algorithm': agg_df['algorithm'], 'seed_win_count': 0.0})
    agg_df = agg_df.merge(win_df, on='algorithm', how='left')
    agg_df['seed_win_count'] = agg_df['seed_win_count'].fillna(0.0)
    agg_df['seed_win_rate'] = agg_df['seed_win_count'] / agg_df['n_seeds_completed'].replace(0, np.nan)
    agg_df['seed_win_rate'] = agg_df['seed_win_rate'].fillna(0.0)

    # Final aggregate rank based on the mean overall_score if available.
    if 'overall_score_mean' in agg_df.columns:
        agg_df['aggregate_rank'] = agg_df['overall_score_mean'].rank(method='dense', ascending=True)
        agg_df = agg_df.sort_values(['aggregate_rank', 'overall_score_mean', 'algorithm']).reset_index(drop=True)
    else:
        agg_df = agg_df.sort_values(['algorithm']).reset_index(drop=True)
        agg_df['aggregate_rank'] = np.arange(1, len(agg_df) + 1)

    # Reorder common columns toward the front.
    preferred_front = [
        'algorithm', 'aggregate_rank', 'n_seeds_completed', 'seed_win_count', 'seed_win_rate',
        'overall_score_mean', 'overall_score_std',
        'hypervolume_approx_mean', 'hypervolume_approx_std',
        'igd_like_mean', 'igd_like_std',
        'spacing_mean', 'spacing_std',
        'mean_ideal_distance_mean', 'mean_ideal_distance_std',
        'runtime_sec_mean', 'runtime_sec_std',
        'best_f1_mean', 'best_f1_std',
        'best_f2_mean', 'best_f2_std',
        'best_f3_mean', 'best_f3_std',
        'pareto_size_mean', 'pareto_size_std',
    ]
    remaining = [c for c in agg_df.columns if c not in preferred_front]
    ordered = [c for c in preferred_front if c in agg_df.columns] + remaining
    return agg_df[ordered].copy()


def run_multi_seed_benchmark(df: pd.DataFrame,
                             scenarios: List[Dict[str, Any]],
                             params: Dict[str, float],
                             bounds: Dict[str, Tuple[float, float]],
                             algorithm_cfgs: Dict[str, Dict[str, Any]],
                             algorithms: Optional[List[str]] = None,
                             seeds: Optional[Sequence[int]] = None,
                             n_seeds: int = 20,
                             hv_samples: int = 12000) -> Dict[str, Any]:
    """
    Run the full multi-algorithm benchmark across multiple random seeds.

    This is the recommended way to make claims about which algorithm performs
    best overall, because it reports average performance and variability.

    Returns a dictionary containing per-seed outputs plus aggregated summary
    tables with mean and standard deviation.
    """
    algorithms = algorithms or list(algorithm_cfgs.keys())
    if seeds is None:
        seeds = list(range(1, int(n_seeds) + 1))
    else:
        seeds = [int(s) for s in seeds]
        if len(seeds) == 0:
            raise ValueError('seeds must not be empty.')

    per_seed_summaries = []
    per_seed_histories: Dict[str, pd.DataFrame] = {}
    per_seed_results: Dict[str, pd.DataFrame] = {}
    per_seed_runtimes = []
    enabled_algorithms = list(algorithms)

    for seed in seeds:
        cfgs_seed = copy.deepcopy(algorithm_cfgs)
        for algo in enabled_algorithms:
            cfgs_seed.setdefault(algo, {})
            cfgs_seed[algo]['seed'] = int(seed)

        outputs_seed = run_multi_algorithm_benchmark(
            df=df,
            scenarios=scenarios,
            params=params,
            bounds=bounds,
            algorithm_cfgs=cfgs_seed,
            algorithms=enabled_algorithms,
            hv_samples=hv_samples,
        )

        summary_df = outputs_seed['summary'].copy()
        summary_df['seed'] = int(seed)
        per_seed_summaries.append(summary_df)

        for algo, runtime_sec in outputs_seed.get('runtimes', {}).items():
            per_seed_runtimes.append({
                'seed': int(seed),
                'algorithm': algo,
                'runtime_sec': float(runtime_sec),
            })

        for algo, hist_df in outputs_seed.get('histories', {}).items():
            if hist_df is None or hist_df.empty:
                continue
            tmp = hist_df.copy()
            tmp['seed'] = int(seed)
            if 'algorithm' not in tmp.columns:
                tmp['algorithm'] = algo
            key = f'{algo}'
            per_seed_histories[key] = pd.concat([per_seed_histories.get(key, pd.DataFrame()), tmp], ignore_index=True)

        for algo, res_df in outputs_seed.get('results', {}).items():
            if res_df is None or res_df.empty:
                continue
            tmp = res_df.copy()
            tmp['seed'] = int(seed)
            if 'algorithm' not in tmp.columns:
                tmp['algorithm'] = algo
            key = f'{algo}'
            per_seed_results[key] = pd.concat([per_seed_results.get(key, pd.DataFrame()), tmp], ignore_index=True)

    if per_seed_summaries:
        seed_summary_df = pd.concat(per_seed_summaries, ignore_index=True)
    else:
        seed_summary_df = pd.DataFrame()

    aggregate_summary_df = summarize_multi_seed_benchmark(seed_summary_df)
    runtimes_df = pd.DataFrame(per_seed_runtimes)
    pareto_front_df = build_global_pareto_front(per_seed_results)

    return {
        'seed_summary': seed_summary_df,
        'aggregate_summary': aggregate_summary_df,
        'histories': per_seed_histories,
        'results': per_seed_results,
        'pareto_front': pareto_front_df,
        'runtimes': runtimes_df,
        'enabled_algorithms': enabled_algorithms,
        'seeds': list(seeds),
        'symbol_table': build_full_symbol_table(),
        'objective_columns': list(OBJECTIVE_COLUMNS),
        'reporting_note': (
            'Aggregate conclusions should be based on the multi-seed summary '
            'mean and standard deviation, not on a single-seed benchmark.'
        ),
    }


def plot_multi_seed_benchmark(aggregate_summary_df: pd.DataFrame) -> None:
    """Simple error-bar plots for multi-seed benchmark results."""
    if aggregate_summary_df is None or aggregate_summary_df.empty:
        print('No aggregate multi-seed results to plot.')
        return

    dfp = aggregate_summary_df.copy()
    plots = [
        ('overall_score_mean', 'overall_score_std', 'Mean overall score across seeds', 'overall score'),
        ('hypervolume_approx_mean', 'hypervolume_approx_std', 'Hypervolume across seeds', 'hypervolume'),
        ('igd_like_mean', 'igd_like_std', 'IGD-like metric across seeds', 'IGD-like'),
        ('runtime_sec_mean', 'runtime_sec_std', 'Runtime across seeds', 'seconds'),
    ]
    for mean_col, std_col, title, ylabel in plots:
        if mean_col not in dfp.columns:
            continue
        yerr = dfp[std_col] if std_col in dfp.columns else None
        plt.figure(figsize=(10, 4))
        plt.errorbar(dfp['algorithm'], dfp[mean_col], yerr=yerr, fmt='o', capsize=4)
        plt.title(title)
        plt.ylabel(ylabel)
        plt.tight_layout()
        plt.show()


# ===========================================================================
# Real equipment selection extension
# ===========================================================================

# Keep legacy references so the script can still fall back to the continuous
# planning model when use_real_equipment_selection is False.
_legacy_build_symbol_table = build_symbol_table
_legacy_build_full_symbol_table = build_full_symbol_table
_legacy_dispatch_grid_mode = dispatch_grid_mode
_legacy_simulate_island_scenario = simulate_island_scenario
_legacy_evaluate_candidate = evaluate_candidate
_legacy_build_results_df_from_population = build_results_df_from_population
_legacy_run_nsga2 = run_nsga2
_legacy_assess_practical_meaning = assess_practical_meaning
_legacy_evaluate_population = evaluate_population

REAL_EQUIPMENT_DEFAULTS = {
    "use_real_equipment_selection": True,
    "bess_catalog_c_rate": 0.50,
    "catalog_pv_max_kw": 3000.0,
    "catalog_bess_max_kwh": 12000.0,
    "include_diesel_in_island_mode": True,
    "annual_outage_events": 1.0,
    "diesel_life_years": 15,
    "diesel_fixed_om_fraction_of_capex": 0.03,
    "diesel_variable_cost_per_kwh": 0.32,
    "diesel_emission_factor_kg_per_kwh": 0.75,
    "ev_pile_unit_kw_assumption": 100.0,
}


def _first_matching_column(df: pd.DataFrame, candidates: List[str]) -> str:
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        key = str(cand).strip().lower()
        if key in lower_map:
            return lower_map[key]
    raise KeyError(f"Could not find any of columns {candidates} in sheet columns {list(df.columns)}")


def _clean_numeric_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def read_real_equipment_catalogs(equipment_xlsx_path: str,
                                 params_override: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if not os.path.exists(equipment_xlsx_path):
        raise FileNotFoundError(f"Equipment Excel file not found: {equipment_xlsx_path}")

    params_local = dict(REAL_EQUIPMENT_DEFAULTS)
    if params_override:
        params_local.update(params_override)

    xls = pd.ExcelFile(equipment_xlsx_path)

    # PV sheet
    pv_raw = pd.read_excel(equipment_xlsx_path, sheet_name="PV_Price")
    pv_qty_col = _first_matching_column(pv_raw, ["Pannel Quantity", "Panel Quantity"])
    pv_power_col = _first_matching_column(pv_raw, ["100% Generate power (W)", "100% Generate Power (W)"])
    pv_cost_col = _first_matching_column(pv_raw, ["Estimated cost ($2.5/W)"])
    pv_df = pd.DataFrame({
        "panel_quantity": _clean_numeric_series(pv_raw[pv_qty_col]),
        "power_w": _clean_numeric_series(pv_raw[pv_power_col]),
        "capex_usd": _clean_numeric_series(pv_raw[pv_cost_col]),
    }).dropna()
    pv_df = pv_df[(pv_df["panel_quantity"] > 0) & (pv_df["power_w"] > 0) & (pv_df["capex_usd"] > 0)].copy()
    pv_unit_kw = float((pv_df["power_w"] / pv_df["panel_quantity"]).median() / 1000.0)
    pv_unit_cost_usd = float((pv_df["capex_usd"] / pv_df["panel_quantity"]).median())
    pv_listed_max_panels = int(pv_df["panel_quantity"].max())

    # BESS sheet
    bess_raw = pd.read_excel(equipment_xlsx_path, sheet_name="BESS_Price")
    bess_rack_col = _first_matching_column(bess_raw, ["Rack cabinet"])
    bess_kwh_col = _first_matching_column(bess_raw, ["BESS(kWh)"])
    bess_cost_col = _first_matching_column(bess_raw, ["All-in capex cost estimate of $125/kWh"])
    bess_df = pd.DataFrame({
        "rack_count": _clean_numeric_series(bess_raw[bess_rack_col]),
        "energy_kwh": _clean_numeric_series(bess_raw[bess_kwh_col]),
        "capex_usd": _clean_numeric_series(bess_raw[bess_cost_col]),
    }).dropna()
    bess_df = bess_df[(bess_df["rack_count"] > 0) & (bess_df["energy_kwh"] > 0) & (bess_df["capex_usd"] > 0)].copy()
    bess_unit_kwh = float((bess_df["energy_kwh"] / bess_df["rack_count"]).median())
    bess_unit_cost_usd = float((bess_df["capex_usd"] / bess_df["rack_count"]).median())
    bess_unit_kw = float(bess_unit_kwh * float(params_local["bess_catalog_c_rate"]))
    bess_listed_max_racks = int(bess_df["rack_count"].max())

    # Diesel sheet
    diesel_raw = pd.read_excel(equipment_xlsx_path, sheet_name="Diesel_Price")
    diesel_model_col = _first_matching_column(diesel_raw, ["Genset model(CAT) "])
    diesel_kw_col = _first_matching_column(diesel_raw, ["Output power (kW)"])
    diesel_cost_col = _first_matching_column(diesel_raw, ["Estimate cost (US$)"])
    diesel_df = pd.DataFrame({
        "diesel_model": diesel_raw[diesel_model_col].astype(str).str.strip(),
        "diesel_kw": _clean_numeric_series(diesel_raw[diesel_kw_col]),
        "capex_usd": _clean_numeric_series(diesel_raw[diesel_cost_col]),
    }).dropna()
    diesel_df = diesel_df[(diesel_df["diesel_kw"] > 0) & (diesel_df["capex_usd"] > 0)].copy()
    diesel_df.insert(0, "diesel_option_index", np.arange(1, len(diesel_df) + 1, dtype=int))
    diesel_none = pd.DataFrame([{
        "diesel_option_index": 0,
        "diesel_model": "No diesel",
        "diesel_kw": 0.0,
        "capex_usd": 0.0,
    }])
    diesel_options = pd.concat([diesel_none, diesel_df], ignore_index=True)

    # EV charger sheet, kept for completeness. The default optimization does not
    # choose EV piles because the current objective set does not include charger
    # service coverage.
    ev_raw = pd.read_excel(equipment_xlsx_path, sheet_name="EV ChargePile_Price")
    ev_qty_col = _first_matching_column(ev_raw, ["Pile quantity"])
    ev_cost_col = _first_matching_column(ev_raw, ["Estimate cost (US$)"])
    ev_df = pd.DataFrame({
        "pile_quantity": _clean_numeric_series(ev_raw[ev_qty_col]),
        "capex_usd": _clean_numeric_series(ev_raw[ev_cost_col]),
    }).dropna()
    ev_df = ev_df[(ev_df["pile_quantity"] > 0) & (ev_df["capex_usd"] > 0)].copy()
    ev_unit_count = 1
    ev_unit_cost_usd = float((ev_df["capex_usd"] / ev_df["pile_quantity"]).median())
    ev_unit_kw = float(params_local["ev_pile_unit_kw_assumption"])

    return {
        "equipment_xlsx_path": equipment_xlsx_path,
        "pv_table": pv_df.reset_index(drop=True),
        "bess_table": bess_df.reset_index(drop=True),
        "diesel_table": diesel_options.reset_index(drop=True),
        "ev_table": ev_df.reset_index(drop=True),
        "pv_unit_kw": pv_unit_kw,
        "pv_unit_cost_usd": pv_unit_cost_usd,
        "pv_listed_max_panels": pv_listed_max_panels,
        "bess_unit_kwh": bess_unit_kwh,
        "bess_unit_kw": bess_unit_kw,
        "bess_unit_cost_usd": bess_unit_cost_usd,
        "bess_listed_max_racks": bess_listed_max_racks,
        "diesel_options": diesel_options.reset_index(drop=True),
        "ev_unit_count": ev_unit_count,
        "ev_unit_kw": ev_unit_kw,
        "ev_unit_cost_usd": ev_unit_cost_usd,
    }


def summarize_real_equipment_catalogs(catalogs: Dict[str, Any]) -> pd.DataFrame:
    diesel_nonzero = catalogs["diesel_table"][catalogs["diesel_table"]["diesel_option_index"] > 0].copy()
    return pd.DataFrame([
        {
            "equipment_group": "PV panels",
            "selection_basis": "integer panel count",
            "unit_capacity": catalogs["pv_unit_kw"],
            "unit_capacity_unit": "kW per panel",
            "unit_capex_usd": catalogs["pv_unit_cost_usd"],
            "notes": f"Listed sheet spans up to {catalogs['pv_listed_max_panels']} panels; the model can scale panel count above that listed range using the same unit cost.",
        },
        {
            "equipment_group": "BESS racks",
            "selection_basis": "integer rack count",
            "unit_capacity": catalogs["bess_unit_kwh"],
            "unit_capacity_unit": "kWh per rack",
            "unit_capex_usd": catalogs["bess_unit_cost_usd"],
            "notes": f"Battery power is inferred from the user-set C-rate. Current default C-rate is {catalogs['bess_unit_kw'] / max(catalogs['bess_unit_kwh'], 1e-9):.2f}.",
        },
        {
            "equipment_group": "Diesel genset",
            "selection_basis": "single model index",
            "unit_capacity": float(diesel_nonzero['diesel_kw'].min()) if not diesel_nonzero.empty else 0.0,
            "unit_capacity_unit": "kW minimum listed model",
            "unit_capex_usd": float(diesel_nonzero['capex_usd'].min()) if not diesel_nonzero.empty else 0.0,
            "notes": f"{len(diesel_nonzero)} listed nonzero diesel options plus the no-diesel option.",
        },
        {
            "equipment_group": "EV fast charger",
            "selection_basis": "integer pile count, optional extension",
            "unit_capacity": catalogs["ev_unit_kw"],
            "unit_capacity_unit": "kW per pile",
            "unit_capex_usd": catalogs["ev_unit_cost_usd"],
            "notes": "Read from the uploaded equipment workbook. Not activated in the default objective set.",
        },
    ])


def build_real_equipment_params(equipment_xlsx_path: str,
                                base_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    params = dict(DEFAULT_MODEL_PARAMS)
    params.update(REAL_EQUIPMENT_DEFAULTS)
    if base_params:
        params.update(base_params)
    catalogs = read_real_equipment_catalogs(equipment_xlsx_path, params_override=params)
    params["equipment_catalogs"] = catalogs
    params["equipment_xlsx_path"] = equipment_xlsx_path
    params["use_real_equipment_selection"] = True
    return params


def build_real_equipment_bounds(params: Dict[str, Any]) -> Dict[str, Tuple[float, float]]:
    catalogs = params["equipment_catalogs"]
    max_pv_panels = int(math.ceil(float(params.get("catalog_pv_max_kw", DEFAULT_BOUNDS["pv_kw"][1])) / max(catalogs["pv_unit_kw"], 1e-9)))
    max_bess_racks = int(math.ceil(float(params.get("catalog_bess_max_kwh", DEFAULT_BOUNDS["bess_kwh"][1])) / max(catalogs["bess_unit_kwh"], 1e-9)))
    max_diesel_option = int(catalogs["diesel_table"]["diesel_option_index"].max())
    return {
        "pv_kw": (0.0, float(max_pv_panels)),
        "bess_kwh": (0.0, float(max_bess_racks)),
        "bess_kw": (0.0, float(max_diesel_option)),
    }


def decode_real_equipment_candidate(candidate: Tuple[float, float, float],
                                    params: Dict[str, Any]) -> Dict[str, Any]:
    catalogs = params.get("equipment_catalogs")
    if catalogs is None:
        raise ValueError("Real equipment catalogs are missing from params. Call build_real_equipment_params() first.")

    bounds = build_real_equipment_bounds(params)
    n_panels = int(np.clip(np.round(float(candidate[0])), bounds["pv_kw"][0], bounds["pv_kw"][1]))
    n_racks = int(np.clip(np.round(float(candidate[1])), bounds["bess_kwh"][0], bounds["bess_kwh"][1]))
    diesel_index = int(np.clip(np.round(float(candidate[2])), bounds["bess_kw"][0], bounds["bess_kw"][1]))

    diesel_row = catalogs["diesel_table"].loc[catalogs["diesel_table"]["diesel_option_index"] == diesel_index]
    if diesel_row.empty:
        diesel_row = catalogs["diesel_table"].iloc[[0]]
    diesel_row = diesel_row.iloc[0]

    pv_kw = float(n_panels * catalogs["pv_unit_kw"])
    bess_kwh = float(n_racks * catalogs["bess_unit_kwh"])
    bess_kw = float(n_racks * catalogs["bess_unit_kw"])
    diesel_kw = float(diesel_row["diesel_kw"])

    return {
        "pv_panel_count": n_panels,
        "bess_rack_count": n_racks,
        "diesel_option_index": int(diesel_index),
        "diesel_model": str(diesel_row["diesel_model"]),
        "diesel_kw": diesel_kw,
        "X_pv_kw": pv_kw,
        "E_b_kwh": bess_kwh,
        "P_b_kw": bess_kw,
        "pv_capex_usd": float(n_panels * catalogs["pv_unit_cost_usd"]),
        "bess_capex_usd": float(n_racks * catalogs["bess_unit_cost_usd"]),
        "diesel_capex_usd": float(diesel_row["capex_usd"]),
    }


def candidate_cache_key(candidate: Tuple[float, float, float],
                        params: Dict[str, Any]) -> Tuple[Any, ...]:
    if params.get("use_real_equipment_selection", False):
        d = decode_real_equipment_candidate(candidate, params)
        return ("catalog", int(d["pv_panel_count"]), int(d["bess_rack_count"]), int(d["diesel_option_index"]))
    return tuple(round(float(v), 6) for v in np.asarray(candidate, dtype=float).tolist())


def build_symbol_table() -> pd.DataFrame:
    df = _legacy_build_symbol_table().copy()

    def _replace(symbol: str, definition: str, notes: Optional[str] = None):
        mask = df["Symbol"] == symbol
        if mask.any():
            df.loc[mask, "Definition"] = definition
            if notes is not None:
                df.loc[mask, "Notes"] = notes

    _replace("X_pv", "Installed PV capacity derived from selected PV panels", "Derived from integer PV panel count when the catalog model is active")
    _replace("E_b", "Installed battery energy capacity derived from selected rack cabinets", "Derived from integer BESS rack count when the catalog model is active")
    _replace("P_b", "Installed battery power capacity", "In the catalog model, battery power is inferred from rack count times the assumed rack C-rate")
    _replace("C_pv_ann", "Annualized PV cost from the selected PV panel count", "Uses equipment capex from the uploaded workbook plus annual fixed O&M")
    _replace("C_bess_ann", "Annualized battery cost from the selected rack count", "Uses equipment capex from the uploaded workbook plus annual fixed O&M")

    extra_rows = [
        ("N_pv", "Decision variable", "Number of selected PV panels", "panel", "Integer equipment-selection variable"),
        ("N_bess", "Decision variable", "Number of selected BESS rack cabinets", "rack", "Integer equipment-selection variable"),
        ("i_diesel", "Decision variable", "Selected diesel genset option index", "-", "0 means no diesel; positive values map to the uploaded diesel catalog"),
        ("P_diesel", "Derived term", "Diesel genset rated active power", "kW", "Derived from the selected diesel option"),
        ("C_diesel_fix_ann", "Derived term", "Annualized fixed diesel ownership cost", "$/year", "Uses diesel capex from the equipment workbook plus assumed fixed O&M"),
        ("E_diesel,s", "Derived metric", "Diesel energy generated in outage scenario s", "kWh", "Used for expected annual variable cost and emissions"),
        ("C_diesel_var_ann", "Derived term", "Expected annual diesel operating cost", "$/year", "Scenario-weighted diesel energy times annual outage event count and variable fuel cost"),
        ("F2_diesel", "Derived term", "Expected annual diesel emissions", "kg CO2/year", "Scenario-weighted diesel energy times annual outage event count and diesel emission factor"),
        ("lambda_out", "Parameter", "Expected number of representative outage events per year", "event/year", "User-editable assumption for annualizing outage diesel use"),
        ("gamma_bess", "Parameter", "Assumed BESS C-rate used to infer battery power from rack count", "1/h", "Needed because the uploaded BESS sheet does not provide rack kW ratings"),
    ]
    return pd.concat([df, pd.DataFrame(extra_rows, columns=df.columns)], ignore_index=True)


def build_full_symbol_table() -> pd.DataFrame:
    return pd.concat([build_symbol_table(), build_algorithm_symbol_table()], ignore_index=True)


def annualized_pv_cost_from_design(design: Dict[str, Any],
                                   params: Dict[str, Any]) -> float:
    crf = capital_recovery_factor(float(params["discount_rate"]), int(params["pv_life_years"]))
    pv_kw = float(design["X_pv_kw"])
    return float(design["pv_capex_usd"] * crf + pv_kw * float(params["pv_fixed_om_per_kw_year"]))


def annualized_bess_cost_from_design(design: Dict[str, Any],
                                     params: Dict[str, Any]) -> float:
    crf = capital_recovery_factor(float(params["discount_rate"]), int(params["bess_life_years"]))
    e_b_kwh = float(design["E_b_kwh"])
    p_b_kw = float(design["P_b_kw"])
    # The uploaded BESS workbook provides all-in energy-side capex. The inverter
    # power selection is inferred from the user-set C-rate and therefore no extra
    # power-capex line item is added here.
    return float(
        design["bess_capex_usd"] * crf
        + e_b_kwh * float(params["bess_fixed_om_per_kwh_year"])
        + p_b_kw * float(params.get("bess_fixed_om_per_kw_year", 0.0))
    )


def annualized_diesel_fixed_cost_from_design(design: Dict[str, Any],
                                             params: Dict[str, Any]) -> float:
    diesel_capex = float(design["diesel_capex_usd"])
    if diesel_capex <= 0.0:
        return 0.0
    crf = capital_recovery_factor(float(params["discount_rate"]), int(params["diesel_life_years"]))
    fixed_om = diesel_capex * float(params["diesel_fixed_om_fraction_of_capex"])
    return float(diesel_capex * crf + fixed_om)


def dispatch_grid_mode(candidate: Tuple[float, float, float],
                       df: pd.DataFrame,
                       params: Dict[str, Any]) -> Dict[str, Any]:
    if not params.get("use_real_equipment_selection", False):
        return _legacy_dispatch_grid_mode(candidate, df, params)

    design = decode_real_equipment_candidate(candidate, params)
    x_pv_kw = float(design["X_pv_kw"])
    e_b_kwh = float(design["E_b_kwh"])
    p_b_kw = float(design["P_b_kw"])

    n = len(df)
    dt = float(df["dt_hours"].iloc[0])
    load = df["load_kw"].to_numpy(dtype=float)
    phi = df["pv_availability_pu"].to_numpy(dtype=float)
    price = df["price_per_kwh"].to_numpy(dtype=float)
    ef = df["ef_grid_kg_per_kwh"].to_numpy(dtype=float)

    soc_min = params["soc_min"] * e_b_kwh
    soc_max = params["soc_max"] * e_b_kwh
    reserve_soc = min(soc_max, max(soc_min, params["island_reserve_soc_ratio"] * e_b_kwh))
    initial_soc = min(soc_max, max(soc_min, params["initial_soc_ratio"] * e_b_kwh))
    target_soc = min(soc_max, max(reserve_soc, params["target_soc_ratio"] * e_b_kwh))
    eta_ch = params["eta_ch"]
    eta_dis = params["eta_dis"]
    contract_limit = params["contract_limit_kw"]

    g = np.zeros(n, dtype=float)
    pv_used = np.zeros(n, dtype=float)
    ch = np.zeros(n, dtype=float)
    dis = np.zeros(n, dtype=float)
    soc_series = np.zeros(n, dtype=float)
    cur = np.zeros(n, dtype=float)
    contract_violation_kw = np.zeros(n, dtype=float)

    soc = initial_soc
    price_std = float(np.std(price))
    use_price_arbitrage = price_std > 1e-6
    high_price_threshold = np.quantile(price, params["discharge_price_quantile"]) if use_price_arbitrage else np.inf
    low_price_threshold = np.quantile(price, params["grid_charge_price_quantile"]) if use_price_arbitrage else -np.inf

    for t in range(n):
        pv_potential = max(0.0, phi[t] * x_pv_kw)
        pv_to_load = min(load[t], pv_potential)
        remaining_load = load[t] - pv_to_load
        pv_surplus = pv_potential - pv_to_load

        charge_from_pv = 0.0
        if e_b_kwh > 0.0 and p_b_kw > 0.0 and pv_surplus > 0.0:
            charge_from_pv = min(
                p_b_kw,
                pv_surplus,
                max(0.0, (soc_max - soc) / (eta_ch * dt)) if dt > 0 else 0.0,
            )
            soc += charge_from_pv * eta_ch * dt
            pv_surplus -= charge_from_pv

        discharge = 0.0
        if e_b_kwh > 0.0 and p_b_kw > 0.0 and remaining_load > 0.0:
            if price[t] >= high_price_threshold or remaining_load > contract_limit:
                discharge = min(
                    p_b_kw,
                    remaining_load,
                    max(0.0, (soc - reserve_soc) * eta_dis / dt) if dt > 0 else 0.0,
                )
                soc -= discharge / eta_dis * dt
                remaining_load -= discharge

        grid_charge = 0.0
        if (
            e_b_kwh > 0.0 and p_b_kw > 0.0
            and params.get("allow_grid_charging", False)
            and price[t] <= low_price_threshold
        ):
            spare_contract = max(0.0, contract_limit - remaining_load) if params.get("limit_grid_charge_by_contract", True) else p_b_kw
            grid_charge = min(
                p_b_kw - charge_from_pv,
                spare_contract,
                max(0.0, (soc_max - soc) / (eta_ch * dt)) if dt > 0 else 0.0,
            )
            soc += grid_charge * eta_ch * dt

        grid_import = remaining_load + grid_charge
        pv_used[t] = pv_to_load + charge_from_pv
        cur[t] = max(0.0, pv_surplus)
        ch[t] = charge_from_pv + grid_charge
        dis[t] = discharge
        g[t] = max(0.0, grid_import)
        contract_violation_kw[t] = max(0.0, g[t] - contract_limit)
        soc_series[t] = soc

    energy_import_kwh = float(np.sum(g) * dt)
    energy_cost = float(np.sum(g * price) * dt)
    demand_charge_cost = float(params["monthly_demand_charge_per_kw"] * 12.0 * np.max(g))
    contract_penalty_cost = float(params["contract_violation_penalty_per_kw"] * np.max(contract_violation_kw))
    emissions_kg = float(np.sum(g * ef) * dt)

    return {
        "g_kw": g,
        "pv_used_kw": pv_used,
        "ch_kw": ch,
        "dis_kw": dis,
        "soc_kwh": soc_series,
        "cur_kw": cur,
        "contract_violation_kw": contract_violation_kw,
        "energy_import_kwh": energy_import_kwh,
        "energy_cost_usd": energy_cost,
        "demand_charge_cost_usd": demand_charge_cost,
        "contract_penalty_cost_usd": contract_penalty_cost,
        "emissions_kg": emissions_kg,
        "peak_grid_kw": float(np.max(g)),
    }


def simulate_island_scenario(candidate: Tuple[float, float, float],
                             df: pd.DataFrame,
                             scenario: Dict[str, Any],
                             grid_soc_series: Optional[np.ndarray],
                             params: Dict[str, Any]) -> Dict[str, Any]:
    if not params.get("use_real_equipment_selection", False):
        return _legacy_simulate_island_scenario(candidate, df, scenario, grid_soc_series, params)

    design = decode_real_equipment_candidate(candidate, params)
    x_pv_kw = float(design["X_pv_kw"])
    e_b_kwh = float(design["E_b_kwh"])
    p_b_kw = float(design["P_b_kw"])
    diesel_kw = float(design["diesel_kw"]) if params.get("include_diesel_in_island_mode", True) else 0.0

    dt = float(df["dt_hours"].iloc[0])
    eta_ch = params["eta_ch"]
    eta_dis = params["eta_dis"]
    soc_min = params["soc_min"] * e_b_kwh
    soc_max = params["soc_max"] * e_b_kwh

    start_idx = int(scenario["start_idx"])
    n_steps = int(scenario["n_steps"])
    end_idx = min(len(df), start_idx + n_steps)

    if params["island_initial_soc_policy"] == "from_grid" and grid_soc_series is not None and len(grid_soc_series) > start_idx:
        soc = float(np.clip(grid_soc_series[start_idx], soc_min, soc_max))
    else:
        soc = float(np.clip(params["island_initial_soc_ratio"] * e_b_kwh, soc_min, soc_max))

    load = df["load_kw"].iloc[start_idx:end_idx].to_numpy(dtype=float)
    phi = df["pv_availability_pu"].iloc[start_idx:end_idx].to_numpy(dtype=float)
    crit_ratio = float(scenario.get("critical_load_ratio", 0.40))
    critical_load = load * crit_ratio

    m = len(critical_load)
    ch = np.zeros(m, dtype=float)
    dis = np.zeros(m, dtype=float)
    soc_series = np.zeros(m, dtype=float)
    cur = np.zeros(m, dtype=float)
    ls = np.zeros(m, dtype=float)
    pv_used = np.zeros(m, dtype=float)
    diesel_dispatch = np.zeros(m, dtype=float)

    for k in range(m):
        pv_potential = max(0.0, phi[k] * x_pv_kw)
        pv_to_load = min(critical_load[k], pv_potential)
        remaining_load = critical_load[k] - pv_to_load
        pv_surplus = pv_potential - pv_to_load

        charge_from_pv = 0.0
        if e_b_kwh > 0.0 and p_b_kw > 0.0 and pv_surplus > 0.0:
            charge_from_pv = min(
                p_b_kw,
                pv_surplus,
                max(0.0, (soc_max - soc) / (eta_ch * dt)) if dt > 0 else 0.0,
            )
            soc += charge_from_pv * eta_ch * dt
            pv_surplus -= charge_from_pv

        discharge = 0.0
        if e_b_kwh > 0.0 and p_b_kw > 0.0 and remaining_load > 0.0:
            discharge = min(
                p_b_kw,
                remaining_load,
                max(0.0, (soc - soc_min) * eta_dis / dt) if dt > 0 else 0.0,
            )
            soc -= discharge / eta_dis * dt
            remaining_load -= discharge

        diesel_out = 0.0
        if diesel_kw > 0.0 and remaining_load > 0.0:
            diesel_out = min(diesel_kw, remaining_load)
            remaining_load -= diesel_out

        pv_used[k] = pv_to_load + charge_from_pv
        cur[k] = max(0.0, pv_surplus)
        ch[k] = charge_from_pv
        dis[k] = discharge
        diesel_dispatch[k] = diesel_out
        ls[k] = max(0.0, remaining_load)
        soc_series[k] = soc

    critical_energy = float(np.sum(critical_load) * dt)
    lost_energy = float(np.sum(ls) * dt)
    diesel_energy = float(np.sum(diesel_dispatch) * dt)

    return {
        "scenario_name": scenario["name"],
        "weight": float(scenario.get("weight", 1.0)),
        "critical_energy_kwh": critical_energy,
        "lost_energy_kwh": lost_energy,
        "diesel_energy_kwh": diesel_energy,
        "lpsp": (lost_energy / critical_energy) if critical_energy > 1e-12 else 1.0,
        "pv_used_kw": pv_used,
        "ch_kw": ch,
        "dis_kw": dis,
        "diesel_kw": diesel_dispatch,
        "soc_kwh": soc_series,
        "cur_kw": cur,
        "ls_kw": ls,
    }


def evaluate_candidate(candidate: Tuple[float, float, float],
                       df: pd.DataFrame,
                       scenarios: List[Dict[str, Any]],
                       params: Dict[str, Any]) -> Tuple[Tuple[float, float, float], Dict[str, Any]]:
    if not params.get("use_real_equipment_selection", False):
        return _legacy_evaluate_candidate(candidate, df, scenarios, params)

    design = decode_real_equipment_candidate(candidate, params)
    grid_result = dispatch_grid_mode(candidate, df, params)
    pv_cost = annualized_pv_cost_from_design(design, params)
    bess_cost = annualized_bess_cost_from_design(design, params)
    diesel_fixed_cost = annualized_diesel_fixed_cost_from_design(design, params)

    island_results = [
        simulate_island_scenario(candidate, df, scenario, grid_result["soc_kwh"], params)
        for scenario in scenarios
    ]

    weighted_lost = sum(r["weight"] * r["lost_energy_kwh"] for r in island_results)
    weighted_critical = sum(r["weight"] * r["critical_energy_kwh"] for r in island_results)
    weighted_diesel_energy = sum(r["weight"] * r.get("diesel_energy_kwh", 0.0) for r in island_results)

    aggregate_lpsp = weighted_lost / weighted_critical if weighted_critical > 1e-12 else 1.0
    annual_outage_events = float(params.get("annual_outage_events", 1.0))
    annual_diesel_energy = annual_outage_events * weighted_diesel_energy
    diesel_variable_cost = annual_diesel_energy * float(params["diesel_variable_cost_per_kwh"])
    diesel_emissions = annual_diesel_energy * float(params["diesel_emission_factor_kg_per_kwh"])

    f1 = (
        pv_cost
        + bess_cost
        + diesel_fixed_cost
        + grid_result["energy_cost_usd"]
        + grid_result["demand_charge_cost_usd"]
        + grid_result["contract_penalty_cost_usd"]
        + diesel_variable_cost
    )
    f2 = grid_result["emissions_kg"] + diesel_emissions
    f3 = float(grid_result["energy_import_kwh"])

    metrics = {
        "candidate": tuple(candidate),
        "design": design,
        "pv_cost_usd_per_year": pv_cost,
        "bess_cost_usd_per_year": bess_cost,
        "diesel_fixed_cost_usd_per_year": diesel_fixed_cost,
        "diesel_variable_cost_usd_per_year": diesel_variable_cost,
        "annual_diesel_energy_kwh": annual_diesel_energy,
        "annual_diesel_emissions_kg": diesel_emissions,
        "grid_result": grid_result,
        "island_results": island_results,
        "aggregate_lpsp": aggregate_lpsp,
        "f3_energy_import_kwh": f3,
    }
    return (float(f1), float(f2), float(f3)), metrics


def evaluate_population(population: np.ndarray,
                        df: pd.DataFrame,
                        scenarios: List[Dict[str, Any]],
                        params: Dict[str, Any],
                        cache: Dict[Any, Tuple[Tuple[float, float, float], Dict[str, Any]]]) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    if not params.get("use_real_equipment_selection", False):
        return _legacy_evaluate_population(population, df, scenarios, params, cache)

    objectives = np.zeros((len(population), 3), dtype=float)
    metrics_list: List[Dict[str, Any]] = []

    for i, ind in enumerate(population):
        key = candidate_cache_key(tuple(ind.tolist()), params)
        if key not in cache:
            cache[key] = evaluate_candidate(tuple(ind.tolist()), df, scenarios, params)
        obj, metrics = cache[key]
        objectives[i, :] = obj
        metrics_list.append(metrics)
    return objectives, metrics_list


def build_results_df_from_population(population: np.ndarray,
                                     objectives: np.ndarray,
                                     df: pd.DataFrame,
                                     scenarios: List[Dict[str, Any]],
                                     params: Dict[str, Any],
                                     cache: Dict[Any, Tuple[Tuple[float, float, float], Dict[str, Any]]],
                                     algorithm_name: Optional[str] = None) -> pd.DataFrame:
    if not params.get("use_real_equipment_selection", False):
        return _legacy_build_results_df_from_population(population, objectives, df, scenarios, params, cache, algorithm_name)

    pareto_pop, pareto_obj = get_first_front(population, objectives)
    rows = []
    for ind, obj in zip(pareto_pop, pareto_obj):
        key = candidate_cache_key(tuple(ind.tolist()), params)
        if key not in cache:
            cache[key] = evaluate_candidate(tuple(ind.tolist()), df, scenarios, params)
        _, metrics = cache[key]
        design = metrics["design"]
        row = {
            "pv_panel_count": int(design["pv_panel_count"]),
            "bess_rack_count": int(design["bess_rack_count"]),
            "diesel_option_index": int(design["diesel_option_index"]),
            "diesel_model": str(design["diesel_model"]),
            "diesel_power_kw": float(design["diesel_kw"]),
            "X_pv_kw": float(design["X_pv_kw"]),
            "E_b_kwh": float(design["E_b_kwh"]),
            "P_b_kw": float(design["P_b_kw"]),
            "f1_cost_usd_per_year": float(obj[0]),
            "f2_emissions_kg_per_year": float(obj[1]),
            F3_OBJECTIVE_COLUMN: float(obj[2]),
            "peak_grid_kw": float(metrics["grid_result"]["peak_grid_kw"]),
            "energy_import_kwh": float(metrics["grid_result"]["energy_import_kwh"]),
            LPSP_METRIC_COLUMN: float(metrics.get("aggregate_lpsp", np.nan)),
            "annual_energy_cost_usd": float(metrics["grid_result"]["energy_cost_usd"]),
            "annual_pv_cost_usd": float(metrics["pv_cost_usd_per_year"]),
            "annual_bess_cost_usd": float(metrics["bess_cost_usd_per_year"]),
            "annual_diesel_fixed_cost_usd": float(metrics["diesel_fixed_cost_usd_per_year"]),
            "annual_diesel_variable_cost_usd": float(metrics["diesel_variable_cost_usd_per_year"]),
            "annual_diesel_energy_kwh": float(metrics["annual_diesel_energy_kwh"]),
            "annual_diesel_emissions_kg": float(metrics["annual_diesel_emissions_kg"]),
        }
        if algorithm_name is not None:
            row["algorithm"] = algorithm_name
        rows.append(row)

    results_df = pd.DataFrame(rows)
    if results_df.empty:
        return results_df

    results_df = (
        results_df
        .drop_duplicates()
        .sort_values(by=get_objective_columns(results_df))
        .reset_index(drop=True)
    )
    return results_df


def run_nsga2(df: pd.DataFrame,
              scenarios: List[Dict[str, Any]],
              params: Dict[str, Any],
              bounds: Dict[str, Tuple[float, float]],
              ga_cfg: Dict[str, Any]) -> Tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    if not params.get("use_real_equipment_selection", False):
        return _legacy_run_nsga2(df, scenarios, params, bounds, ga_cfg)

    rng = random.Random(ga_cfg["seed"])
    np.random.seed(ga_cfg["seed"])

    lower = np.array([bounds["pv_kw"][0], bounds["bess_kwh"][0], bounds["bess_kw"][0]], dtype=float)
    upper = np.array([bounds["pv_kw"][1], bounds["bess_kwh"][1], bounds["bess_kw"][1]], dtype=float)

    def random_population(size: int) -> np.ndarray:
        return lower + (upper - lower) * np.random.rand(size, len(lower))

    cache: Dict[Any, Tuple[Tuple[float, float, float], Dict[str, Any]]] = {}
    population = random_population(ga_cfg["population_size"])
    objectives, _ = evaluate_population(population, df, scenarios, params, cache)
    population, objectives, crowding = environmental_selection(population, objectives, ga_cfg["population_size"])

    history = []
    for gen in range(1, ga_cfg["n_generations"] + 1):
        fronts, ranks = fast_non_dominated_sort(objectives)
        crowding = np.zeros(len(population), dtype=float)
        for front in fronts:
            cd = crowding_distance(objectives, front)
            for local_idx, global_idx in enumerate(front):
                crowding[global_idx] = cd[local_idx]

        offspring = []
        while len(offspring) < ga_cfg["population_size"]:
            i1 = tournament_select(population, ranks, crowding, rng)
            i2 = tournament_select(population, ranks, crowding, rng)
            p1 = population[i1]
            p2 = population[i2]

            if rng.random() < ga_cfg["crossover_prob"]:
                c1, c2 = sbx_crossover(p1, p2, lower, upper, ga_cfg["sbx_eta"], rng)
            else:
                c1, c2 = p1.copy(), p2.copy()

            c1 = polynomial_mutation(c1, lower, upper, ga_cfg["poly_eta"], ga_cfg["mutation_prob"] / len(lower), rng)
            c2 = polynomial_mutation(c2, lower, upper, ga_cfg["poly_eta"], ga_cfg["mutation_prob"] / len(lower), rng)

            offspring.append(c1)
            if len(offspring) < ga_cfg["population_size"]:
                offspring.append(c2)

        offspring = np.array(offspring, dtype=float)
        offspring_obj, _ = evaluate_population(offspring, df, scenarios, params, cache)

        merged_pop = np.vstack([population, offspring])
        merged_obj = np.vstack([objectives, offspring_obj])

        population, objectives, _ = environmental_selection(merged_pop, merged_obj, ga_cfg["population_size"])

        history.append({
            "generation": gen,
            "f1_min": float(np.min(objectives[:, 0])),
            "f2_min": float(np.min(objectives[:, 1])),
            "f3_min": float(np.min(objectives[:, 2])),
        })

    results_df = build_results_df_from_population(
        population,
        objectives,
        df,
        scenarios,
        params,
        cache,
        algorithm_name="NSGA2",
    )
    history_df = pd.DataFrame(history)
    return population, history_df, results_df


def assess_practical_meaning(results_df: pd.DataFrame,
                             lpsp_threshold: float = 0.05) -> pd.DataFrame:
    if results_df is None or results_df.empty:
        return pd.DataFrame()

    if "pv_panel_count" not in results_df.columns:
        return _legacy_assess_practical_meaning(results_df, lpsp_threshold=lpsp_threshold)

    out = []
    df = results_df.copy()
    lpsp_col = get_lpsp_metric_column(df)
    best_cost = df.loc[df["f1_cost_usd_per_year"].idxmin()]
    if lpsp_col is not None:
        feasible = df[df[lpsp_col] <= lpsp_threshold].copy()
        zero_lpsp = df[df[lpsp_col] <= 1e-9].copy()
    else:
        feasible = pd.DataFrame()
        zero_lpsp = pd.DataFrame()

    def _pack(case_name: str, row: pd.Series, note: str) -> Dict[str, Any]:
        return {
            "case": case_name,
            "pv_panel_count": int(row["pv_panel_count"]),
            "bess_rack_count": int(row["bess_rack_count"]),
            "diesel_option_index": int(row["diesel_option_index"]),
            "diesel_model": str(row["diesel_model"]),
            "diesel_power_kw": float(row["diesel_power_kw"]),
            "X_pv_kw": float(row["X_pv_kw"]),
            "E_b_kwh": float(row["E_b_kwh"]),
            "P_b_kw": float(row["P_b_kw"]),
            "f1_cost_usd_per_year": float(row["f1_cost_usd_per_year"]),
            "f2_emissions_kg_per_year": float(row["f2_emissions_kg_per_year"]),
            F3_OBJECTIVE_COLUMN: float(row[F3_OBJECTIVE_COLUMN]),
            LPSP_METRIC_COLUMN: float(row.get(LPSP_METRIC_COLUMN, np.nan)),
            "practical_note": note,
        }

    out.append(_pack(
        "lowest_cost",
        best_cost,
        "Useful as a lower-cost reference only. If LPSP remains high, this is not deployment-ready for islanded resilience."
    ))

    if not feasible.empty:
        row = feasible.loc[feasible["f1_cost_usd_per_year"].idxmin()]
        out.append(_pack(
            f"lowest_cost_with_lpsp_metric_le_{lpsp_threshold}",
            row,
            "Best practical starting point when small residual outage risk is acceptable."
        ))

    if not zero_lpsp.empty:
        row = zero_lpsp.loc[zero_lpsp["f1_cost_usd_per_year"].idxmin()]
        out.append(_pack(
            "lowest_cost_with_zero_lpsp",
            row,
            "Suitable for strict islanded service targets. Check whether diesel reliance or storage oversizing matches the campus resilience policy."
        ))

    return pd.DataFrame(out)


def prepare_real_equipment_case_from_uploaded_zip(zip_path: str,
                                                  equipment_xlsx_path: str,
                                                  case_name: str = DEFAULT_BENCHMARK_CASE,
                                                  extract_dir: str = "/content",
                                                  overwrite: bool = True,
                                                  params_override: Optional[Dict[str, Any]] = None,
                                                  scenario_durations_hours: Optional[List[float]] = None) -> Dict[str, Any]:
    zip_info = get_case_configs_from_uploaded_zip(zip_path, extract_dir=extract_dir, overwrite=overwrite)
    cases = zip_info["cases"]
    if case_name not in cases:
        raise KeyError(f"Requested case {case_name!r} not found. Available cases: {list(cases.keys())}")

    case_cfg = dict(cases[case_name])
    df, meta = load_case_from_raw_folder(return_metadata=True, **case_cfg)

    params = build_real_equipment_params(equipment_xlsx_path, base_params=params_override)
    bounds = build_real_equipment_bounds(params)
    durations = scenario_durations_hours or [4.0, 8.0, 24.0]
    scenarios = create_outage_scenarios(
        df,
        durations_hours=durations,
        critical_load_ratio=float(params_override.get("critical_load_ratio", 0.40)) if params_override else 0.40,
    )

    return {
        "zip_info": zip_info,
        "case_name": case_name,
        "case_cfg": case_cfg,
        "df": df,
        "metadata": meta,
        "params": params,
        "bounds": bounds,
        "scenarios": scenarios,
        "catalog_summary": summarize_real_equipment_catalogs(params["equipment_catalogs"]),
        "symbol_table": build_full_symbol_table(),
    }



# Override the case-preparation helper so it does not hard-code /content for
# intermediate preprocessed files. This keeps the notebook portable.
def prepare_real_equipment_case_from_uploaded_zip(zip_path: str,
                                                  equipment_xlsx_path: str,
                                                  case_name: str = DEFAULT_BENCHMARK_CASE,
                                                  extract_dir: str = "/content",
                                                  overwrite: bool = True,
                                                  params_override: Optional[Dict[str, Any]] = None,
                                                  scenario_durations_hours: Optional[List[float]] = None) -> Dict[str, Any]:
    zip_info = get_case_configs_from_uploaded_zip(zip_path, extract_dir=extract_dir, overwrite=overwrite)
    cases = zip_info["cases"]
    if case_name not in cases:
        raise KeyError(f"Requested case {case_name!r} not found. Available cases: {list(cases.keys())}")

    case_cfg = dict(cases[case_name])
    safe_case_name = str(case_name).replace(" ", "_")
    intermediate_dir = os.path.join(zip_info["data_root"], "_preprocessed_case_" + safe_case_name)
    case_cfg["output_dir"] = intermediate_dir

    df, meta = load_case_from_raw_folder(return_metadata=True, **case_cfg)

    params = build_real_equipment_params(equipment_xlsx_path, base_params=params_override)
    bounds = build_real_equipment_bounds(params)
    durations = scenario_durations_hours or [4.0, 8.0, 24.0]
    critical_ratio = float(params_override.get("critical_load_ratio", 0.40)) if params_override else 0.40
    scenarios = create_outage_scenarios(
        df,
        durations_hours=durations,
        critical_load_ratio=critical_ratio,
    )

    return {
        "zip_info": zip_info,
        "case_name": case_name,
        "case_cfg": case_cfg,
        "df": df,
        "metadata": meta,
        "params": params,
        "bounds": bounds,
        "scenarios": scenarios,
        "catalog_summary": summarize_real_equipment_catalogs(params["equipment_catalogs"]),
        "symbol_table": build_full_symbol_table(),
    }
