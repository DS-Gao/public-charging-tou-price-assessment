"""Reproduce station-month service-fee levels from the five bundled processed inputs."""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "inputs" / "levels"
QA = ROOT / "qa" / "levels"
REPORT = ROOT / "level_check" / "REPORT.md"
DAILY_PATH = RESULTS / "A1_daily_charger_sums.parquet"
FULLMONTH_PATH = RESULTS / "A1_fullmonth_units_v2.csv"
POWER_PATH = RESULTS / "A1_station_month_power_v2.csv"
FROZEN_SUMMARY_PATH = RESULTS / "energy_weighted_summary.csv"
FROZEN_BOOTSTRAP_PATH = RESULTS / "energy_bootstrap.json"

MONTHS = ["2025-01", "2025-07"]
N_BOOT = 2000
BOOT_SEED = 20260920
MAIN_LABELS = ["<30", "30-<120", ">=120"]
ALT_LABELS = ["<60", "60-<180", ">=180"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def relpath(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def write_csv(df: pd.DataFrame, name: str) -> None:
    df.to_csv(QA / name, index=False, encoding="utf-8", float_format="%.12g")


def make_group(power: pd.Series, cutoffs, labels) -> pd.Series:
    z = pd.cut(power, [-np.inf, *cutoffs, np.inf], right=False, labels=labels)
    return z.astype(object).where(z.notna(), "Unknown")


def weighted_median(values: np.ndarray, counts: np.ndarray) -> float:
    """Median of values repeated by integer station bootstrap counts."""
    keep = np.isfinite(values) & (counts > 0)
    values = values[keep]
    counts = counts[keep].astype(np.int64, copy=False)
    if values.size == 0 or counts.sum() == 0:
        return float("nan")
    order = np.argsort(values, kind="mergesort")
    values = values[order]
    counts = counts[order]
    csum = np.cumsum(counts)
    total = int(csum[-1])
    lo_target = (total - 1) // 2
    hi_target = total // 2
    lo = float(values[np.searchsorted(csum, lo_target + 1, side="left")])
    hi = float(values[np.searchsorted(csum, hi_target + 1, side="left")])
    return (lo + hi) / 2.0



def main() -> None:
    QA.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    expected = json.loads((RESULTS / "SHA256.json").read_text(encoding="utf-8"))
    for name, digest in expected.items():
        if sha256(RESULTS / name) != digest:
            raise ValueError(f"Processed input checksum mismatch: {name}")
    # Frozen processed inputs.  No raw orders or extraction files are opened.
    daily = pd.read_parquet(
        DAILY_PATH,
        columns=["month", "station_id", "segment_id", "tariff_day", "pile_id", "n", "kwh", "S_fee", "E_fee", "T_fee"],
    )
    full = pd.read_csv(FULLMONTH_PATH, low_memory=False)
    power = pd.read_csv(POWER_PATH, low_memory=False)
    frozen_summary = pd.read_csv(FROZEN_SUMMARY_PATH, low_memory=False)

    # Basic processed-input and duplicate-boundary checks.
    daily_key = ["month", "station_id", "segment_id", "tariff_day", "pile_id"]
    duplicate_daily_keys = int(daily.duplicated(daily_key).sum())
    daily_month_n = daily.groupby("month", sort=True)["n"].sum().to_dict()
    daily_station_month = daily.groupby(["month", "station_id"], sort=False).size().reset_index(name="rows")
    daily_agg = (
        daily.groupby(["month", "station_id"], as_index=False, sort=False)
        .agg(
            session_n=("n", "sum"),
            kwh=("kwh", "sum"),
            service_fee=("S_fee", "sum"),
            electricity_fee=("E_fee", "sum"),
            total_fee=("T_fee", "sum"),
            daily_rows=("kwh", "size"),
        )
    )
    daily_agg["service_vwap"] = daily_agg["service_fee"] / daily_agg["kwh"]

    assert pd.api.types.is_bool_dtype(full["H_vwap"]) and full["H_vwap"].notna().all()
    full_key = ["month", "station_id"]
    full_power_nunique = full.groupby(full_key, dropna=False)["observed_max_power"].nunique(dropna=False)
    full_type_nunique = full.groupby(full_key, dropna=False)["construction_site"].nunique(dropna=False)
    full_power_conflicts = int((full_power_nunique > 1).sum())
    full_type_conflicts = int((full_type_nunique > 1).sum())
    station_month = (
        full.groupby(full_key, as_index=False, sort=False, dropna=False)
        .agg(
            H=("H_vwap", "any"),
            H_comparison_rows=("H_vwap", "sum"),
            observed_max_power=("observed_max_power", "first"),
            construction_site=("construction_site", "first"),
            comparison_rows=("H_vwap", "size"),
        )
    )
    station_month["group_30_120"] = make_group(station_month["observed_max_power"], [30, 120], MAIN_LABELS)
    station_month["group_60_180"] = make_group(station_month["observed_max_power"], [60, 180], ALT_LABELS)

    levels = station_month.merge(daily_agg, on=full_key, how="left", validate="one_to_one")
    levels["type"] = levels["construction_site"].fillna("Unknown")
    levels["service_vwap"] = levels["service_fee"] / levels["kwh"]
    # Preserve the exact observations used to draw the two July empirical distributions.
    july = levels.loc[levels["H"] & levels["month"].eq("2025-07")
                      & levels["group_30_120"].isin(["30-<120", ">=120"]),
                      ["station_id", "group_30_120", "service_vwap"]]
    assert july["station_id"].is_unique and july["service_vwap"].notna().all()
    july.sort_values(["group_30_120", "station_id"]).to_csv(
        QA / "july_station_levels.csv", index=False, float_format="%.17g")
    power_check = levels.merge(power[full_key + ["observed_max_power"]], on=full_key,
                               how="left", validate="one_to_one", suffixes=("", "_frozen"), indicator=True)
    assert power_check["_merge"].eq("both").all()
    assert np.allclose(power_check["observed_max_power"], power_check["observed_max_power_frozen"],
                       rtol=0, atol=0, equal_nan=True)
    h_levels = levels[levels["H"]].copy()
    h_known = h_levels[h_levels["observed_max_power"].notna()].copy()

    # Endpoint equivalence is a direct audit that each native segment is
    # represented once in daily sums.  The repeated endpoint rows are never
    # summed to form the station-month level.
    segment_agg = (
        daily.groupby(["month", "station_id", "segment_id"], as_index=False, sort=False)
        .agg(kwh_daily=("kwh", "sum"), service_fee_daily=("S_fee", "sum"))
    )
    endpoint_checks = []
    for side in ["L", "R"]:
        endpoint = full[["month", "station_id", f"segment_{side}", f"kwh_{side}", f"S_vwap_{side}"]].copy()
        endpoint = endpoint.rename(columns={f"segment_{side}": "segment_id"})
        endpoint = endpoint.merge(segment_agg, on=["month", "station_id", "segment_id"], how="left", validate="many_to_one")
        endpoint["service_vwap_daily"] = endpoint["service_fee_daily"] / endpoint["kwh_daily"]
        endpoint_checks.append(
            {
                "side": side,
                "rows": len(endpoint),
                "missing_segment_aggregate": int(endpoint["kwh_daily"].isna().sum()),
                "max_abs_kwh_error": float((endpoint[f"kwh_{side}"] - endpoint["kwh_daily"]).abs().max()),
                "max_abs_service_vwap_error": float((endpoint[f"S_vwap_{side}"] - endpoint["service_vwap_daily"]).abs().max()),
            }
        )
    endpoint_checks_df = pd.DataFrame(endpoint_checks)
    write_csv(endpoint_checks_df, "endpoint_checks.csv")

    # Match the frozen Section 3.3 H membership counts.  This is a comparison
    # audit, not the data source for service-level aggregation.
    h_rows = full[full["H_vwap"]].copy()
    h_rows["group_30_120"] = make_group(h_rows["observed_max_power"], [30, 120], MAIN_LABELS)
    h_rows["group_60_180"] = make_group(h_rows["observed_max_power"], [60, 180], ALT_LABELS)
    membership_rows = []
    for month in MONTHS:
        for group in MAIN_LABELS + ["Unknown"]:
            got = h_rows[(h_rows["month"] == month) & (h_rows["group_30_120"] == group)]
            expected = frozen_summary[
                (frozen_summary["month"] == month)
                & (frozen_summary["weighting"] == "weight")
                & (frozen_summary["grouping"] == "power_group")
                & (frozen_summary["group"] == group)
            ]
            expected_n = int(expected["n"].iloc[0]) if len(expected) else 0
            expected_stations = int(expected["stations"].iloc[0]) if len(expected) else 0
            membership_rows.append(
                {
                    "month": month,
                    "group": group,
                    "actual_H_comparison_rows": int(len(got)),
                    "frozen_H_comparison_rows": expected_n,
                    "actual_H_stations": int(got["station_id"].nunique()),
                    "frozen_H_stations": expected_stations,
                    "rows_match": bool(len(got) == expected_n),
                    "stations_match": bool(got["station_id"].nunique() == expected_stations),
                }
            )
    membership_df = pd.DataFrame(membership_rows)
    write_csv(membership_df, "membership_check.csv")

    # Main descriptive table.  N is one station-month unit per station and
    # month.  The energy-weighted mean is sum(service fee)/sum(kWh), which is
    # also the kWh-weighted mean of station-month VWAPs.
    summary_rows = []
    schemes = [("30_120", "group_30_120", MAIN_LABELS), ("60_180", "group_60_180", ALT_LABELS)]
    for scheme, group_col, labels in schemes:
        for month in MONTHS:
            for group in labels:
                z = h_known[(h_known["month"] == month) & (h_known[group_col] == group)]
                q1 = float(z["service_vwap"].quantile(0.25)) if len(z) else np.nan
                q3 = float(z["service_vwap"].quantile(0.75)) if len(z) else np.nan
                summary_rows.append(
                    {
                        "scheme": scheme,
                        "month": month,
                        "power_group": group,
                        "station_month_n": int(len(z)),
                        "station_n": int(z["station_id"].nunique()),
                        "kwh_total": float(z["kwh"].sum()),
                        "median_rmb_per_kwh": float(z["service_vwap"].median()) if len(z) else np.nan,
                        "q1_rmb_per_kwh": q1,
                        "q3_rmb_per_kwh": q3,
                        "iqr_rmb_per_kwh": q3 - q1 if len(z) else np.nan,
                        "energy_weighted_mean_rmb_per_kwh": float(z["service_fee"].sum() / z["kwh"].sum()) if len(z) else np.nan,
                    }
                )
    summary_df = pd.DataFrame(summary_rows)
    write_csv(summary_df, "group_summary.csv")

    # Frozen 2,368-site station bootstrap.  One shared station draw is used
    # for both power groups in every draw and for both months, preserving the
    # paired resampling protocol.  A sampled station carries its entire
    # station-month level.  Sites without an H member in that month contribute
    # no value to that month's median, just as they have no H comparison.
    sites = sorted(full["station_id"].dropna().unique())
    frozen_settings = json.loads(FROZEN_BOOTSTRAP_PATH.read_text(encoding="utf-8-sig"))
    assert (len(sites), N_BOOT, BOOT_SEED) == (
        frozen_settings["n_stations"], frozen_settings["draws"], frozen_settings["seed"])
    site_index = {site: i for i, site in enumerate(sites)}
    rng = np.random.default_rng(BOOT_SEED)
    draw_indices = np.empty((N_BOOT, len(sites)), dtype=np.int64)
    for b in range(N_BOOT):
        draw_indices[b] = rng.integers(0, len(sites), len(sites))

    boot_draw_rows = []
    boot_summary_rows = []
    for scheme, group_col, labels in schemes:
        middle, high = labels[-2], labels[-1]
        for month in MONTHS:
            value_arrays = {}
            for group in [middle, high]:
                z = h_known[(h_known["month"] == month) & (h_known[group_col] == group)]
                values = np.full(len(sites), np.nan)
                for row in z[["station_id", "service_vwap"]].itertuples(index=False):
                    values[site_index[row.station_id]] = float(row.service_vwap)
                value_arrays[group] = values

            differences = []
            high_medians = []
            middle_medians = []
            for b in range(N_BOOT):
                counts = np.bincount(draw_indices[b], minlength=len(sites))
                middle_median = weighted_median(value_arrays[middle], counts)
                high_median = weighted_median(value_arrays[high], counts)
                difference = high_median - middle_median
                middle_medians.append(middle_median)
                high_medians.append(high_median)
                differences.append(difference)
                boot_draw_rows.append(
                    {
                        "scheme": scheme,
                        "month": month,
                        "draw": b,
                        "middle_group": middle,
                        "high_group": high,
                        "middle_median": middle_median,
                        "high_median": high_median,
                        "high_minus_middle": difference,
                    }
                )
            diffs = np.asarray(differences, dtype=float)
            point_middle = float(h_known[(h_known["month"] == month) & (h_known[group_col] == middle)]["service_vwap"].median())
            point_high = float(h_known[(h_known["month"] == month) & (h_known[group_col] == high)]["service_vwap"].median())
            boot_summary_rows.append(
                {
                    "scheme": scheme,
                    "month": month,
                    "middle_group": middle,
                    "high_group": high,
                    "middle_station_n": int(np.isfinite(value_arrays[middle]).sum()),
                    "high_station_n": int(np.isfinite(value_arrays[high]).sum()),
                    "point_middle_median": point_middle,
                    "point_high_median": point_high,
                    "point_high_minus_middle": point_high - point_middle,
                    "bootstrap_mean_difference": float(np.mean(diffs)),
                    "ci95_low": float(np.quantile(diffs, 0.025)),
                    "ci95_high": float(np.quantile(diffs, 0.975)),
                    "bootstrap_draws": N_BOOT,
                    "bootstrap_seed": BOOT_SEED,
                    "bootstrap_frame_stations": len(sites),
                }
            )
    boot_draws_df = pd.DataFrame(boot_draw_rows)
    boot_summary_df = pd.DataFrame(boot_summary_rows)
    write_csv(boot_draws_df, "bootstrap_draws.csv")
    write_csv(boot_summary_df, "bootstrap_summary.csv")

    # The publication instruction uses the total number of H stations in a
    # site type. Keep small and empty component groups visible.
    type_rows = []
    for scheme, group_col, labels in schemes:
        middle, high = labels[-2], labels[-1]
        for month in MONTHS:
            zmonth = h_levels[h_levels["month"] == month]
            types = sorted(zmonth["type"].dropna().astype(str).unique())
            for typ in types:
                stratum = zmonth[zmonth["type"] == typ]
                row = {"scheme": scheme, "month": month, "construction_site": typ,
                       "H_station_n": int(stratum["station_id"].nunique()),
                       "unknown_power_n": int(stratum["observed_max_power"].isna().sum())}
                for group in labels:
                    zg = zmonth[(zmonth["type"] == typ) & (zmonth[group_col] == group)]
                    row[f"n_{group}"] = int(len(zg))
                    row[f"median_{group}"] = float(zg["service_vwap"].median()) if len(zg) else np.nan
                assert sum(row[f"n_{group}"] for group in labels) + row["unknown_power_n"] == row["H_station_n"]
                row["both_compared_groups_n_ge_20"] = bool(row[f"n_{middle}"] >= 20 and row[f"n_{high}"] >= 20)
                type_rows.append(row)
    type_df = pd.DataFrame(type_rows)
    write_csv(type_df, "type_summary.csv")

    # Hashes and compact machine checks.
    hash_paths = [
        ("daily_station_period_processed", DAILY_PATH),
        ("fullmonth_comparison_processed", FULLMONTH_PATH),
        ("station_month_power_processed", POWER_PATH),
        ("frozen_energy_summary", FROZEN_SUMMARY_PATH),
        ("frozen_bootstrap_metadata", FROZEN_BOOTSTRAP_PATH),
    ]
    hash_df = pd.DataFrame(
        [{"input": label, "path": relpath(path), "sha256": sha256(path)} for label, path in hash_paths]
    )
    write_csv(hash_df, "input_sha256.csv")

    checks = {
        "daily_path": relpath(DAILY_PATH),
        "daily_rows": int(len(daily)),
        "daily_contained_session_n": int(daily["n"].sum()),
        "daily_contained_session_n_by_month": {str(k): int(v) for k, v in daily_month_n.items()},
        "daily_duplicate_station_segment_day_pile_keys": duplicate_daily_keys,
        "daily_station_month_rows": int(len(daily_station_month)),
        "daily_station_month_rows_by_month": {str(k): int(v) for k, v in daily_station_month.groupby("month").size().items()},
        "fullmonth_rows": int(len(full)),
        "fullmonth_station_month_rows": int(len(station_month)),
        "fullmonth_H_comparison_rows": int(full["H_vwap"].sum()),
        "fullmonth_H_station_months": int(h_levels.groupby("month")["station_id"].nunique().sum()),
        "H_station_months_by_month": {str(k): int(v) for k, v in h_levels.groupby("month")["station_id"].nunique().items()},
        "H_station_union_sites": int(h_levels["station_id"].nunique()),
        "bootstrap_frame_stations": int(len(sites)),
        "bootstrap_draws": N_BOOT,
        "bootstrap_seed": BOOT_SEED,
        "fullmonth_power_conflicting_values": full_power_conflicts,
        "fullmonth_type_conflicting_values": full_type_conflicts,
        "H_station_months_missing_daily_aggregate": int(h_levels["kwh"].isna().sum()),
        "H_station_months_missing_observed_power": int(h_levels["observed_max_power"].isna().sum()),
        "endpoint_missing_segment_aggregate": int(endpoint_checks_df["missing_segment_aggregate"].sum()),
        "endpoint_max_abs_kwh_error": float(endpoint_checks_df["max_abs_kwh_error"].max()),
        "endpoint_max_abs_service_vwap_error": float(endpoint_checks_df["max_abs_service_vwap_error"].max()),
        "membership_rows_match": bool(membership_df["rows_match"].all()),
        "membership_stations_match": bool(membership_df["stations_match"].all()),
    }
    (QA / "checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    assert checks["daily_contained_session_n"] == 6262859 and duplicate_daily_keys == 0
    assert full_power_conflicts == full_type_conflicts == 0
    assert checks["fullmonth_H_comparison_rows"] == 7575 and checks["H_station_union_sites"] == 2233
    assert checks["H_station_months_by_month"] == {"2025-01": 840, "2025-07": 2159}
    assert checks["membership_rows_match"] and checks["membership_stations_match"]
    assert checks["H_station_months_missing_daily_aggregate"] == checks["endpoint_missing_segment_aggregate"] == 0
    assert checks["endpoint_max_abs_kwh_error"] < 1e-6 and checks["endpoint_max_abs_service_vwap_error"] < 1e-10
    assert h_levels["kwh"].gt(0).all() and np.isfinite(h_levels["service_vwap"]).all()

    def money(value):
        return "—" if pd.isna(value) else f"{value:.4f}"

    def group_display(group):
        return group.replace(">=", "≥").replace("-<", "–<")

    report = [
        "# 北京高功率站的站月服务费水平",
        "",
        "按正文第 3.3 节的 30/120 kW 分组，在纳入比较的北京站点中，高功率组的站月服务费中位数在 1 月和 7 月均低于中功率组。正文讨论的则是服务费在分时边界上的变化幅度。这两项观察可以同时成立。水平差本身不足以解释设备成本或运营商的调价动机。",
        "",
        "## 样本与计价",
        "",
        f"一个站在某月只要贡献至少一项保留方向的比较（正文集合 H），就纳入该月。1 月有 {checks['H_station_months_by_month']['2025-01']:,} 站，7 月有 {checks['H_station_months_by_month']['2025-07']:,} 站，两月合并去重为 {checks['H_station_union_sites']:,} 站。站点自举沿用正文局部支持集合 A 的 {len(sites):,} 个站作抽样框。1 月有一站缺失观测功率，计入 H 总数并从功率分组统计中剔除。",
        "",
        "站月服务费 VWAP 等于该站当月全部合格单时段会话的服务费金额之和除以交付电量之和，每笔会话仅计一次。功率取基础有效会话中观测到的最大正额定充电功率。表中中位数给每站相同权重，电量加权均值用全组服务费总额除以全组电量。所有金额均以元/kWh 计。",
        "",
        "## 每月各功率组的水平",
        "",
        "| 分组切点（kW） | 月份 | 观测功率（kW） | 站数 | 中位数 | 第 25 百分位 | 第 75 百分位 | 四分位距 | 电量加权均值 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary_df.iterrows():
        fields = [row["scheme"].replace("_", "/"), row["month"], group_display(row["power_group"]),
                  f"{int(row['station_n']):,}"]
        fields.extend(money(row[key]) for key in ("median_rmb_per_kwh", "q1_rmb_per_kwh", "q3_rmb_per_kwh",
                                                   "iqr_rmb_per_kwh", "energy_weighted_mean_rmb_per_kwh"))
        report.append("| " + " | ".join(fields) + " |")
    report.extend([
        "",
        "## 高功率组减中功率组的中位数差",
        "",
        f"以站为单位有放回重抽 {N_BOOT:,} 次，每次从完整抽样框抽取 {len(sites):,} 站，种子为 {BOOT_SEED}。同一次抽样的站点次数用于两组及两个月。每个站只向其所属功率组贡献当月一个价格。区间取自举差值分布的第 2.5 和第 97.5 百分位。",
        "",
        "| 中、高组划分（kW） | 月份 | 中组站数 | 高组站数 | 中位数差 | 95% 站点自举区间 |",
        "|---|---|---:|---:|---:|---|",
    ])
    for _, row in boot_summary_df.iterrows():
        groups = group_display(row["middle_group"]) + " / " + group_display(row["high_group"])
        report.append(f"| {groups} | {row['month']} | {int(row['middle_station_n']):,} | {int(row['high_station_n']):,} | "
                      f"{money(row['point_high_minus_middle'])} | [{money(row['ci95_low'])}, {money(row['ci95_high'])}] |")
    report.extend([
        "",
        "主分组下，两月的区间均位于零以下。改用 60/180 kW 后，两个月的组间差均缩小。1 月区间跨零，7 月区间仍位于零以下。",
        "",
        "## 同类站点内比较",
        "",
        "按每月同一站点类型中属于 H 的站数至少 20 个列出，沿用 30/120 kW 主分组。类型总数包括低功率站和功率缺失站。† 表示该功率组仅有 1–19 站，横线表示组内无观测。站点类型沿用来源记录的标签。",
        "",
        "| 月份 | 站点类型 | 该类总站数 | 中组站数 | 中组中位数 | 高组站数 | 高组中位数 | 高减中 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    eligible_types = type_df[type_df["scheme"].eq("30_120") & type_df["H_station_n"].ge(20)]
    for _, row in eligible_types.iterrows():
        n_mid, n_high = int(row["n_30-<120"]), int(row["n_>=120"])
        median_mid, median_high = row["median_30-<120"], row["median_>=120"]
        marked = lambda n: str(n) + ("†" if 0 < n < 20 else "")
        report.append(f"| {row['month']} | {row['construction_site']} | {int(row['H_station_n'])} | "
                      f"{marked(n_mid)} | {money(median_mid)} | {marked(n_high)} | {money(median_high)} | {money(median_high - median_mid)} |")
    robust = eligible_types[eligible_types["both_compared_groups_n_ge_20"]]
    assert len(robust) == 7 and (robust["median_>=120"] < robust["median_30-<120"]).all()
    report.extend([
        "",
        "在中、高功率组各有至少 20 站的七个“月份×类型”组合中，高功率组的中位数均较低。7 月公共机构的两组差距约为 0.482 元/kWh，“其他”类约为 0.029 元/kWh。同一站点类型内仍可见组间差异，差值大小随类型而变。运营商、位置、利用率及成本仍需单独数据来区分。",
        "",
        "## 数据核验和复现",
        "",
        f"冻结的逐日汇总有 {len(daily):,} 条记录，覆盖 {int(daily['n'].sum()):,} 笔单时段会话，与正文 Table 1 一致。站、月、原生时段、电价日和充电桩的组合键无重复。全部 {len(full):,} 项比较的两端已分别核对，电量最大绝对差为 {checks['endpoint_max_abs_kwh_error']:.3g} kWh，服务费 VWAP 最大绝对差为 {checks['endpoint_max_abs_service_vwap_error']:.3g} 元/kWh。各月各功率组的比较数和站数均复现 §3.3 的既有基数。",
        "",
        "五个处理后输入及 SHA256 指纹位于 inputs/levels。请从源包解压根目录运行。复算明细保存在 qa/levels。",
        "",
        "~~~powershell",
        "python -I scripts/check_levels.py",
        "~~~",
    ])
    REPORT.write_text("\n".join(report) + "\n", encoding="utf-8", newline="\n")

    print(json.dumps({"report": str(REPORT), "qa": str(QA), **checks}, ensure_ascii=False))


if __name__ == "__main__":
    main()
