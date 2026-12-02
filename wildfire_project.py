"""Settings and shared file conventions for the two Marmaris notebooks."""

from pathlib import Path
from contextlib import contextmanager
from datetime import timedelta
import math
import os
import tempfile

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.features import geometry_mask
from rasterio.mask import mask as raster_mask
from shapely.geometry import mapping

# The batch driver supplies the ID of the current row of candidate_fires.csv.
EFFIS_ID = int(os.environ["WILDFIRE_EVENT"])
EE_PROJECT = os.environ.get("EE_PROJECT", "wildfire-recovery-ml")
CELL_M = 1000  # Proposed hand-off grid; reported in each cell table.
ANALYSIS_M = 20
MASK_CODES = (0, 1, 3, 8, 9, 10)  # Default SCL mask. Classes 7 and 11 are retained.
ADD_SOIL_MOISTURE = False  # Optional proposal extension; requires a fresh climate download.
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OLD = DATA
FIRE = os.environ["WILDFIRE_NAME"]
META = DATA / "metadata" / FIRE
RAW_IMAGES = DATA / "raw/sentinel2" / FIRE
RAW_FIRE = DATA / "raw/fires" / f"{FIRE}.geojson"
RAW_CLIMATE = DATA / "raw/climate" / f"{FIRE}_era5_daily.csv"
CLEAN_CLIMATE = DATA / "processed/climate" / f"{FIRE}_era5_daily_clean.csv"
PROC = DATA / "processed/sentinel2" / FIRE
RAW_PNG = DATA / "previews/raw" / FIRE
PROC_PNG = DATA / "previews/processed" / FIRE
WINDOWS = ("prefire", "postfire_early", "may_0", "may_plus_2y", "may_plus_4y")
BANDS = {10: ("B2", "B3", "B4", "B8"), 20: ("B12", "SCL")}
REF_BANDS = ("B2", "B3", "B4", "B8", "B12")
INDICES = ("NDVI", "NBR")
S2 = "COPERNICUS/S2_SR_HARMONIZED"
ERA = "ECMWF/ERA5_LAND/DAILY_AGGR"
CLIMATE_KEYS = ["climate_cell_id", "date"]
CLIMATE_BANDS = {"temperature_2m": "temperature_2m_K", "total_precipitation_sum": "precipitation_m"}
if ADD_SOIL_MOISTURE:
    CLIMATE_BANDS["volumetric_soil_water_layer_1"] = "soil_moisture_0_7cm_m3m3"


@contextmanager
def atomic_path(path):
    """Publish a file only after its writer has closed successfully."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".partial" + path.suffix)
    os.close(fd)
    temp = Path(name)
    try:
        yield temp
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_csv(frame, path):
    with atomic_path(path) as temp:
        frame.to_csv(temp, index=False)


def portable_path(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def resolve_path(value):
    return ROOT / Path(value)


def event_record():
    selected = gpd.read_file(RAW_FIRE).to_crs(4326)
    if (len(selected) != 1 or str(selected["id"].item()) != str(EFFIS_ID)
            or selected.geometry.is_empty.any() or not selected.geometry.is_valid.all()
            or float(selected["AREA_HA"].item()) <= 1000):
        raise ValueError(f"Check selected event geometry in {RAW_FIRE}")
    return selected


def event_dates(event):
    start = pd.Timestamp(event.FIREDATE.item()).date()
    end = pd.Timestamp(event.FINALDATE.item()).date()
    if end < start:
        raise ValueError("Check EFFIS date order.")
    return start, end


def observation_windows(event):
    start, end = event_dates(event)
    year = end.year + int((end.month, end.day) >= (5, 1))
    periods = [
        ("prefire", start - timedelta(days=30), start, "input"),
        ("postfire_early", end + timedelta(days=1), end + timedelta(days=31), "input"),
    ]
    for label, offset in zip(WINDOWS[2:], (0, 2, 4)):
        periods.append(
            (
                label,
                end.replace(year=year + offset, month=5, day=1),
                end.replace(year=year + offset, month=6, day=1),
                "target",
            )
        )
    frame = pd.DataFrame(periods, columns=["window", "start", "end_exclusive", "role"])
    frame.insert(0, "fire_id", FIRE)
    return frame


def legacy_event_matches(event):
    path = OLD / "raw/fires/marmaris_2021.geojson"
    if not path.exists():
        return False
    other = gpd.read_file(path)
    if len(other) != 1 or "id" not in other or str(other["id"].item()).strip() != str(EFFIS_ID):
        return False
    if event_dates(other) != event_dates(event):
        return False
    crs = event.estimate_utm_crs()
    a, b = event.to_crs(crs).geometry.item(), other.to_crs(crs).geometry.item()
    return a.symmetric_difference(b).area <= 1e-5 * a.area


def analysis_grid(event):
    if CELL_M <= 0 or CELL_M % ANALYSIS_M:
        raise ValueError("CELL_M must be a positive multiple of ANALYSIS_M.")
    projected = event.to_crs(event.estimate_utm_crs())
    left, bottom, right, top = projected.total_bounds
    # Align to whole 1 km cells so all windows share an identical 20 m raster.
    left, bottom = [math.floor(v / CELL_M) * CELL_M for v in (left, bottom)]
    right, top = [math.ceil(v / CELL_M) * CELL_M for v in (right, top)]
    transform = Affine(ANALYSIS_M, 0, left, 0, -ANALYSIS_M, top)
    shape = (int((top - bottom) / ANALYSIS_M), int((right - left) / ANALYSIS_M))
    inside = geometry_mask([mapping(projected.geometry.item())], shape, transform, invert=True)
    return projected.crs, transform, inside


def positive_counts(path, index, event):
    with rasterio.open(path) as src:
        polygon = mapping(event.to_crs(src.crs).geometry.item())
        samples, _ = raster_mask(src, [polygon], indexes=index, crop=True, filled=False)
        return int(np.count_nonzero(samples.compressed() > 0))


def validate_tif(path, resolution):
    with rasterio.open(path) as src:
        if (
            src.count != len(BANDS[resolution])
            or not src.crs
            or not np.allclose(src.res, resolution)
        ):
            raise ValueError(f"Unexpected band count, CRS or resolution in {path}.")
        names = src.descriptions
        if any(names) and tuple(names) != BANDS[resolution]:
            raise ValueError(f"Check the band order in {path}: {names}")


def match_pair(folder, scene):
    """Pair only identical prefixes. Never combine a partial file and a finished file."""
    choices = []
    for ten in sorted(folder.glob(f"{scene}*_10m.tif")):
        prefix = ten.name.removesuffix("_10m.tif")
        if ".partial" in prefix or prefix != scene and not prefix.startswith(scene + "_"):
            continue
        twenty = folder / (prefix + "_20m.tif")
        if twenty.is_file():
            choices.append((ten, twenty))
    # Use the original untagged pair first when both the plain and AOI-tagged pair exist.
    return sorted(choices, key=lambda pair: (len(pair[0].name), pair[0].name))


def expected_dates(event):
    start, end = event_dates(event)
    return pd.date_range(start - timedelta(days=90), end + timedelta(days=30)).strftime("%Y-%m-%d")


def check_climate(frame, cells, event):
    """Require every date and cell exactly once. Count missing measurements separately."""
    if (
        cells.empty
        or cells.climate_cell_id.isna().any()
        or cells.climate_cell_id.duplicated().any()
    ):
        raise ValueError("The climate grid must contain unique, non-empty native cell IDs.")
    keys = CLIMATE_KEYS
    for col in [*keys, "fire_id", *CLIMATE_BANDS.values(), "longitude", "latitude"]:
        if col not in frame:
            raise ValueError(f"Missing daily climate column: {col}")
    if set(frame.fire_id) != {FIRE}:
        raise ValueError("Climate inventory refers to a different event.")
    expected = pd.MultiIndex.from_product(
        [cells.climate_cell_id.astype(str), expected_dates(event)], names=keys
    )
    got = pd.MultiIndex.from_frame(frame[keys].astype(str))
    if got.has_duplicates or len(expected.difference(got)) or len(got.difference(expected)):
        raise ValueError("Unexpected days, missing cell-day rows or duplicate climate records.")
    return frame
