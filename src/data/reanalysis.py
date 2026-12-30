"""Download the daily ERA5 weather inputs from the Open-Meteo archive.

The download writes one JSON file per gauge to data/raw/reanalysis_open_meteo/;
build_reanalysis_frame_from_cache turns those files into
data/processed/reanalysis_daily.parquet without going online again. The gauge
coordinates come from the GRDC basin file (stationbasins.geojson).
Used by scripts/download_reanalysis_data.py and scripts/download_hydro_enrichment.py.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.io import ensure_parent_dir, save_csv, save_json, save_parquet

PROJECT_ROOT = Path(__file__).resolve().parents[2]


ERA5_SEAMLESS_DAILY_VARIABLES = (
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "rain_sum",
    "snowfall_sum",
    "precipitation_hours",
)

ERA5_LAND_DAILY_VARIABLES = (
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
)

MODEL_SPECS = (
    ("era5_seamless", ERA5_SEAMLESS_DAILY_VARIABLES, "era5_", True),
    ("era5_land", ERA5_LAND_DAILY_VARIABLES, "era5_land_", False),
)


@dataclass
class StationRequestSpec:
    """Small container for one station-level reanalysis request."""

    unique_id: str
    latitude: float
    longitude: float
    start_date: str
    end_date: str


def load_station_metadata_from_geojson(path: Path) -> pd.DataFrame:
    """Load station-level metadata from the GRDC basin GeoJSON export."""
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    rows: list[dict[str, object]] = []
    for feature in payload.get("features", []):
        attributes = feature.get("attributes", {})
        if not isinstance(attributes, dict):
            continue

        grdc_no = attributes.get("grdc_no")
        if grdc_no is None:
            continue

        unique_id = str(int(grdc_no)) if float(grdc_no).is_integer() else str(grdc_no)
        rows.append(
            {
                "unique_id": unique_id,
                "area": attributes.get("area"),
                "altitude": attributes.get("altitude"),
                "lat_org": attributes.get("lat_org"),
                "long_org": attributes.get("long_org"),
                "lat_pp": attributes.get("lat_pp"),
                "long_pp": attributes.get("long_pp"),
                "dist_km": attributes.get("dist_km"),
                "area_calc": attributes.get("area_calc"),
            }
        )

    metadata = pd.DataFrame(rows)
    if metadata.empty:
        return metadata
    return metadata.drop_duplicates(subset=["unique_id"], keep="first").reset_index(drop=True)


def build_station_request_specs(
    canonical_df: pd.DataFrame,
    station_metadata_path: Path,
    *,
    min_start_date: str = "1940-01-01",
    coordinate_columns: tuple[str, str] = ("lat_pp", "long_pp"),
) -> list[StationRequestSpec]:
    """Build per-station request specifications from canonical data and metadata."""
    station_metadata = load_station_metadata_from_geojson(station_metadata_path)
    latitude_column, longitude_column = coordinate_columns

    metadata = station_metadata.loc[:, ["unique_id", latitude_column, longitude_column]].copy()
    metadata = metadata.rename(columns={latitude_column: "latitude", longitude_column: "longitude"})
    metadata = metadata.dropna(subset=["latitude", "longitude"]).drop_duplicates(subset=["unique_id"])

    station_dates = canonical_df.groupby("unique_id", dropna=False)["ds"].agg(["min", "max"]).reset_index()
    station_dates["start_date"] = station_dates["min"].dt.strftime("%Y-%m-%d")
    station_dates["end_date"] = station_dates["max"].dt.strftime("%Y-%m-%d")
    station_dates["start_date"] = station_dates["start_date"].clip(lower=min_start_date)

    merged = station_dates.merge(metadata, on="unique_id", how="inner", validate="1:1")
    return [
        StationRequestSpec(
            unique_id=str(row["unique_id"]),
            latitude=float(row["latitude"]),
            longitude=float(row["longitude"]),
            start_date=str(row["start_date"]),
            end_date=str(row["end_date"]),
        )
        for _, row in merged.iterrows()
    ]


def _build_archive_url(
    *,
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    daily_variables: tuple[str, ...],
    model_name: str,
    timezone: str = "Europe/Bratislava",
) -> str:
    """Open-Meteo archive URL for one location."""
    query = urllib.parse.urlencode(
        {
            "latitude": latitude,
            "longitude": longitude,
            "start_date": start_date,
            "end_date": end_date,
            "daily": ",".join(daily_variables),
            "timezone": timezone,
            "models": model_name,
        }
    )
    return f"https://archive-api.open-meteo.com/v1/archive?{query}"


def _build_batch_archive_url(
    station_specs: list[StationRequestSpec],
    *,
    daily_variables: tuple[str, ...],
    model_name: str,
    timezone: str = "Europe/Bratislava",
) -> str:
    """Open-Meteo archive URL for several locations in one request."""
    start_date = min(station_spec.start_date for station_spec in station_specs)
    end_date = max(station_spec.end_date for station_spec in station_specs)
    query = urllib.parse.urlencode(
        {
            "latitude": ",".join(f"{station_spec.latitude:.4f}" for station_spec in station_specs),
            "longitude": ",".join(f"{station_spec.longitude:.4f}" for station_spec in station_specs),
            "start_date": start_date,
            "end_date": end_date,
            "daily": ",".join(daily_variables),
            "timezone": timezone,
            "models": model_name,
        }
    )
    return f"https://archive-api.open-meteo.com/v1/archive?{query}"


def _download_json_via_curl(
    url: str,
    *,
    max_attempts: int = 3,
    retry_wait_seconds: int = 65,
) -> dict[str, Any] | list[dict[str, Any]]:
    """GET a URL with curl and parse the JSON; retry after a pause if the API returns an error."""
    last_payload: dict[str, Any] | list[dict[str, Any]] | None = None
    for attempt in range(1, max_attempts + 1):
        raw_response = subprocess.check_output(["curl", "-sSL", url], text=True)
        payload = json.loads(raw_response)
        if not isinstance(payload, (dict, list)):
            raise ValueError("Expected a JSON object or array from the reanalysis archive API.")
        if isinstance(payload, dict) and payload.get("error"):
            last_payload = payload
            if attempt == max_attempts:
                break
            time.sleep(retry_wait_seconds)
            continue
        return payload

    if isinstance(last_payload, dict):
        raise ValueError(last_payload.get("reason", "The reanalysis archive API returned an error response."))
    raise ValueError("The reanalysis archive API returned an unusable response.")


def _is_error_payload(payload: Any) -> bool:
    """True if the API answered with an error object."""
    return isinstance(payload, dict) and bool(payload.get("error"))


def _load_cached_payload(raw_path: Path) -> dict[str, Any] | None:
    """A cached response, or None if the file is missing or holds an error."""
    if not raw_path.exists():
        return None

    with raw_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if not isinstance(payload, dict) or _is_error_payload(payload):
        return None
    return payload


def _payload_to_frame(payload: dict[str, Any], *, unique_id: str, prefix: str) -> pd.DataFrame:
    """One daily response -> (ds, unique_id, <prefix><variable>...) rows."""
    daily = payload.get("daily")
    if not isinstance(daily, dict):
        raise ValueError("Archive response is missing a daily payload.")
    if "time" not in daily:
        raise ValueError("Archive response is missing daily timestamps.")

    frame = pd.DataFrame({"ds": pd.to_datetime(daily["time"]), "unique_id": unique_id})
    for key, values in daily.items():
        if key == "time":
            continue
        frame[f"{prefix}{key}"] = values
    return frame


def _download_missing_payloads(
    station_specs: list[StationRequestSpec],
    *,
    raw_output_dir: Path,
    model_name: str,
    variable_names: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    """Download (in one batch) the responses not yet cached and save one JSON per gauge."""
    missing_station_specs = []
    payloads_by_station: dict[str, dict[str, Any]] = {}

    for station_spec in station_specs:
        raw_path = raw_output_dir / model_name / f"{station_spec.unique_id}.json"
        cached_payload = _load_cached_payload(raw_path)
        if cached_payload is not None:
            payloads_by_station[station_spec.unique_id] = cached_payload
            continue
        missing_station_specs.append(station_spec)

    if not missing_station_specs:
        return payloads_by_station

    payload = _download_json_via_curl(
        _build_batch_archive_url(
            missing_station_specs,
            daily_variables=variable_names,
            model_name=model_name,
        )
    )
    if not isinstance(payload, list):
        raise ValueError(f"Expected a list response for batched {model_name} requests.")
    if len(payload) != len(missing_station_specs):
        raise ValueError(f"Expected {len(missing_station_specs)} locations for {model_name}, received {len(payload)}.")

    for station_spec, station_payload in zip(missing_station_specs, payload, strict=True):
        raw_path = raw_output_dir / model_name / f"{station_spec.unique_id}.json"
        ensure_parent_dir(raw_path)
        save_json(station_payload, raw_path)
        payloads_by_station[station_spec.unique_id] = station_payload

    return payloads_by_station


def _relative(path: Path) -> str:
    """Path relative to the repository, so that the metadata file holds no machine paths."""
    try:
        return str(Path(os.path.abspath(path)).relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def build_reanalysis_frame_from_cache(
    station_specs: list[StationRequestSpec],
    *,
    raw_output_dir: Path,
    processed_output_path: Path,
    metadata_output_path: Path,
) -> pd.DataFrame:
    """Build the processed reanalysis parquet from cached raw JSON payloads."""
    frames: list[pd.DataFrame] = []
    metadata_rows: list[dict[str, Any]] = []
    available_models: list[str] = []
    per_model_frames: dict[str, dict[str, pd.DataFrame]] = {
        station_spec.unique_id: {} for station_spec in station_specs
    }

    for model_name, _variable_names, prefix, required in MODEL_SPECS:
        model_available = True
        for station_spec in station_specs:
            raw_path = raw_output_dir / model_name / f"{station_spec.unique_id}.json"
            payload = _load_cached_payload(raw_path)
            if payload is None:
                model_available = False
                if required:
                    missing_path = raw_output_dir / model_name / f"{station_spec.unique_id}.json"
                    raise FileNotFoundError(f"Required cached reanalysis payload is missing or invalid: {missing_path}")
                break

            per_model_frames[station_spec.unique_id][model_name] = _payload_to_frame(
                payload,
                unique_id=station_spec.unique_id,
                prefix=prefix,
            )
            metadata_rows.append(
                {
                    "unique_id": station_spec.unique_id,
                    "model_name": model_name,
                    "requested_latitude": station_spec.latitude,
                    "requested_longitude": station_spec.longitude,
                    "resolved_latitude": payload.get("latitude"),
                    "resolved_longitude": payload.get("longitude"),
                    "elevation": payload.get("elevation"),
                    "start_date": station_spec.start_date,
                    "end_date": station_spec.end_date,
                    "raw_path": _relative(raw_path),
                }
            )

        if model_available:
            available_models.append(model_name)

    for station_spec in station_specs:
        station_frame = per_model_frames[station_spec.unique_id]["era5_seamless"]
        for model_name in [candidate for candidate in available_models if candidate != "era5_seamless"]:
            station_frame = station_frame.merge(
                per_model_frames[station_spec.unique_id][model_name],
                on=["unique_id", "ds"],
                how="outer",
                validate="1:1",
            )
        frames.append(station_frame.sort_values("ds", kind="stable").reset_index(drop=True))

    combined = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["unique_id", "ds"], kind="stable")
        .reset_index(drop=True)
    )
    save_parquet(combined, processed_output_path)
    save_csv(pd.DataFrame(metadata_rows), metadata_output_path)
    return combined


def download_open_meteo_reanalysis(
    station_specs: list[StationRequestSpec],
    *,
    raw_output_dir: Path,
    processed_output_path: Path,
    metadata_output_path: Path,
) -> pd.DataFrame:
    """Download public ERA5-style station reanalysis and save one merged parquet file."""
    for model_name, variable_names, _prefix, required in MODEL_SPECS:
        try:
            _download_missing_payloads(
                station_specs,
                raw_output_dir=raw_output_dir,
                model_name=model_name,
                variable_names=variable_names,
            )
        except Exception:
            if required:
                raise

    return build_reanalysis_frame_from_cache(
        station_specs,
        raw_output_dir=raw_output_dir,
        processed_output_path=processed_output_path,
        metadata_output_path=metadata_output_path,
    )
