"""Select and export whole EFFIS events in Marmaris or across Muğla."""
from pathlib import Path
from tempfile import TemporaryDirectory

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parent  # Project directory containing this Python file.
DATA = ROOT / "data" # Directory for project data.
SHP = DATA / "raw/fires/effis/modis.ba.poly.shp" # Default EFFIS burned-area shapefile.
MANIFEST = DATA / "metadata/candidate_fires.csv" # Output CSV listing the selected fires.


def select_events(source=SHP, *, scope="marmaris", source_name=None):
    """Prepare one GeoJSON per event from an EFFIS file or a filtered GeoDataFrame."""
    if scope not in {"marmaris", "mugla"}: # Select by Marmaris district overlap or by Muğla province name.
        raise ValueError("Choose marmaris or mugla.")
    district = gpd.read_file(ROOT / "reference/marmaris_district.geojson")
    if isinstance(source, gpd.GeoDataFrame):
        fires = source  # Fire records supplied directly by the caller.
        dataset = source_name or "EFFIS GeoDataFrame" # Source label for in-memory data.
    else:
        source = Path(source).expanduser().resolve(strict=True) # Absolute path to the existing input file.
        fires = gpd.read_file(source, mask=district if scope == "marmaris" else None, engine="pyogrio") 
        dataset = source_name or source.name
    area = pd.to_numeric(fires["AREA_HA"], errors="coerce")
    dates = pd.to_datetime(fires["FIREDATE"], errors="coerce")
    selected = fires.loc[
        fires["COUNTRY"].astype("string").str.strip().str.upper().isin(
            ["TR", "TUR", "TURKEY", "TÜRKİYE", "TURKIYE"]
        ) & dates.dt.year.eq(2021) & area.gt(1000)
    ].copy()
    if scope == "mugla":
        province = selected["PROVINCE"].astype("string").str.strip().str.casefold()
        selected = selected.loc[province.str.fullmatch(r"mu[ğg?]la", na=False)].copy()
    projected = selected.to_crs(district.estimate_utm_crs())
    if (projected.geometry.isna().any() or projected.geometry.is_empty.any()
            or not projected.geometry.is_valid.all()):
        raise ValueError("Invalid candidate perimeter. Inspect source geometries.")
    boundary = district.to_crs(projected.crs).geometry.union_all()
    fraction = projected.geometry.intersection(boundary).area / projected.geometry.area
    selected["district_fraction"] = fraction
    if scope == "marmaris":
        selected = selected.loc[fraction.gt(0)]
    selected = selected.to_crs(4326).copy()
    ids = pd.to_numeric(selected["id"], errors="raise")
    if ids.isna().any() or (ids % 1 != 0).any() or ids.duplicated().any():
        raise ValueError("Expected a unique integer EFFIS id for each selected event.")
    selected["id"] = ids.astype(int)
    selected = selected.sort_values("id").reset_index(drop=True)
    selected["fire_id"] = scope + "_2021_" + selected["id"].astype(str)
    selected["geometry_path"] = "data/raw/fires/" + selected.fire_id + ".geojson"
    selected["source_dataset"] = dataset
    manifest = pd.DataFrame(selected.drop(columns=selected.geometry.name))
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    for _, row in selected.iterrows():
        path = ROOT / row.geometry_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            output = Path(tmp) / path.name
            selected.loc[[row.name]].to_file(output, driver="GeoJSON", index=False)
            output.replace(path)
    with TemporaryDirectory(dir=MANIFEST.parent) as tmp:
        output = Path(tmp) / MANIFEST.name
        manifest.to_csv(output, index=False)
        output.replace(MANIFEST)
    return manifest
