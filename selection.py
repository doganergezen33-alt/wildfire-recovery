"""Select and export whole EFFIS events in Marmaris, across Muğla, or along Türkiye's
Aegean and Mediterranean coast (several fire years, e.g. 2018-2021)."""
from collections import Counter
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import unicodedata

import geopandas as gpd
import pandas as pd
from shapely.geometry import mapping

ROOT = Path(__file__).resolve().parent  # Project directory containing this Python file.
DATA = ROOT / "data" # Directory for project data.
SHP = DATA / "raw/fires/effis/modis.ba.poly.shp" # Default EFFIS burned-area shapefile.
MANIFEST = DATA / "metadata/candidate_fires.csv" # Output CSV listing the selected 2021 fires (original run).
# Multi-year run: its own manifest and status file, so the 2021 files above are never overwritten.
MANIFEST_MULTIYEAR = DATA / "metadata/candidate_fires_2018_2021.csv"
STATUS_MULTIYEAR = DATA / "metadata/batch_status_2018_2021.csv"

TURKEY = ["TR", "TUR", "TURKEY", "TÜRKİYE", "TURKIYE"]
# Provinces with an Aegean or Mediterranean coastline, written in ASCII (Mediterranean climate).
# Add or remove names here; "icel" is the former name of Mersin.
MEDITERRANEAN_PROVINCES = (
    "canakkale", "balikesir", "izmir", "aydin", "mugla",
    "antalya", "mersin", "icel", "adana", "hatay",
)
# EFFIS land-cover percentages (of the whole perimeter) that count as natural vegetation.
NATURAL_COVER = ["BROADLEA", "CONIFER", "MIXED", "SCLEROPH", "TRANSIT", "OTHERNATLC"]
SCOPES = {"marmaris", "mugla", "mediterranean"}


def fold(text):
    """Lower-case ASCII spelling of a Turkish name; a '?' left by the EFFIS export is kept."""
    text = unicodedata.normalize("NFKD", str(text).strip().casefold())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text.replace("ı", "i")


def province_key(value, names=MEDITERRANEAN_PROVINCES):
    """Return the name in `names` that an EFFIS PROVINCE value spells, otherwise None.

    EFFIS exports can replace Turkish letters with '?' (e.g. 'Mu?la'); here a '?' matches
    exactly one letter, so 'Mu?la' -> 'mugla' and '?zmir' -> 'izmir'.
    """
    if value is None or pd.isna(value):
        return None
    pattern = re.escape(fold(value)).replace(r"\?", "[a-z]")
    hits = [name for name in names if re.fullmatch(pattern, name)]
    return hits[0] if len(hits) == 1 else None


def parse_dates(column):
    """Parse EFFIS date strings one by one.

    EFFIS mixes formats across years (e.g. '2021-08-02 11:57:00' and '2019-08-18'). Without
    format="mixed", pandas infers one format from the first value and turns the others into NaT.
    """
    return pd.to_datetime(column, errors="coerce", format="mixed")


def window_periods(start, end):
    """Observation windows of one event, identical to wildfire_project.observation_windows."""
    year = end.year + int((end.month, end.day) >= (5, 1))
    periods = [
        ("prefire", start - timedelta(days=30), start),
        ("postfire_early", end + timedelta(days=1), end + timedelta(days=31)),
    ]
    for label, offset in zip(("may_0", "may_plus_2y", "may_plus_4y"), (0, 2, 4)):
        periods.append(
            (label, end.replace(year=year + offset, month=5, day=1),
             end.replace(year=year + offset, month=6, day=1))
        )
    return periods


def candidate_pool(fires, *, years=(2018, 2021), min_area_ha=1000,
                   provinces=MEDITERRANEAN_PROVINCES, min_natural_pct=50):
    """Turkish EFFIS events of the chosen years above `min_area_ha`, with an `exclusion` reason.

    An empty `exclusion` marks an eligible event. Events are excluded when the province is not
    in `provinces`, when less than `min_natural_pct` % of the perimeter is natural vegetation,
    or when the event is not a fire-season event (it must start on or after 1 May and end in
    the same year, so that `may_0` is the first May after the fire for every event).
    """
    area = pd.to_numeric(fires["AREA_HA"], errors="coerce")
    country = fires["COUNTRY"].astype("string").str.strip().str.upper()
    turkey = fires.loc[country.isin(TURKEY) & area.gt(min_area_ha)]
    start, end = parse_dates(turkey["FIREDATE"]), parse_dates(turkey["FINALDATE"])
    if start.isna().any():
        print(f"Warning: {int(start.isna().sum())} Turkish EFFIS records have an unreadable FIREDATE "
              f"and are left out: {turkey.loc[start.isna(), 'FIREDATE'].unique()[:5].tolist()}")
    pool = turkey.loc[start.dt.year.between(*years)].copy()
    start, end = start.loc[pool.index], end.loc[pool.index]
    pool["fire_year"] = start.dt.year.astype("Int64")
    pool["province_key"] = pool["PROVINCE"].map(lambda v: province_key(v, provinces))
    pool["natural_pct"] = pool[NATURAL_COVER].apply(pd.to_numeric, errors="coerce").sum(axis=1)
    reasons = pd.Series("", index=pool.index, dtype=object)

    def flag(mask, text):
        reasons.loc[mask & reasons.eq("")] = text

    flag(end.isna() | (end < start), "invalid EFFIS dates")
    flag(pool["province_key"].isna(), "outside the Aegean/Mediterranean province list")
    flag(pool["natural_pct"].lt(min_natural_pct), f"natural cover < {min_natural_pct} %")
    flag((start.dt.month < 5) | (end.dt.year != start.dt.year), "not a fire-season event")
    pool["exclusion"] = reasons
    return pool.sort_values(["fire_year", "AREA_HA"], ascending=[True, False], key=_numeric)


def sentinel2_availability(pool, ee, collection="COPERNICUS/S2_SR_HARMONIZED"):
    """Count Sentinel-2 L2A scenes over each perimeter in each observation window (one request per fire).

    L2A coverage is incomplete before December 2018, so 2018 events may have empty windows.
    """
    s2 = ee.ImageCollection(collection)
    pool = pool.to_crs(4326)
    rows = []
    for _, fire in pool.iterrows():
        start = pd.Timestamp(fire["FIREDATE"]).date()
        end = pd.Timestamp(fire["FINALDATE"]).date()
        polygon = ee.Geometry(mapping(fire[pool.geometry.name]), geodesic=False)
        counts = ee.Dictionary({
            label: s2.filterBounds(polygon).filterDate(str(a), str(b)).size()
            for label, a, b in window_periods(start, end)
        }).getInfo()
        rows.append({"id": fire["id"], **{f"s2_{k}": int(v) for k, v in counts.items()}})
    table = pd.DataFrame(rows)
    columns = [c for c in table.columns if c.startswith("s2_")]
    table["s2_all_windows"] = table[columns].gt(0).all(axis=1)
    return table


def rank_candidates(pool, n_fires, keep_ids=()):
    """Order eligible events for processing and mark the first `n_fires` as primary.

    `keep_ids` (e.g. fires already processed) come first. The remaining events are added one at
    a time from the year that has the fewest selected events so far (earlier year on ties), the
    largest burned area first within a year. Later events are reserves that replace failures.
    """
    eligible = pool.loc[pool["exclusion"].eq("")].copy()
    eligible["id"] = pd.to_numeric(eligible["id"], errors="raise").astype(int)
    missing = sorted(set(keep_ids) - set(eligible["id"]))
    if missing:
        raise ValueError(f"Fires in keep_ids are not eligible: {missing}")
    eligible = eligible.sort_values(["AREA_HA", "id"], ascending=[False, True], key=_numeric)
    year_of = eligible.set_index("id")["fire_year"].astype(int)
    order = [int(i) for i in keep_ids]
    counts = Counter(year_of.loc[order])
    queues = {
        int(y): [i for i in group["id"] if i not in order]
        for y, group in eligible.groupby("fire_year")
    }
    while any(queues.values()):
        year = min((y for y, ids in queues.items() if ids), key=lambda y: (counts[y], y))
        order.append(queues[year].pop(0))
        counts[year] += 1
    ranked = eligible.set_index("id").loc[order].reset_index()
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    ranked["role"] = ["primary" if r <= n_fires else "reserve" for r in ranked["rank"]]
    return ranked


def _numeric(column):
    return pd.to_numeric(column, errors="coerce")


def _same_event(path, row):
    old = gpd.read_file(path)
    if len(old) != 1 or str(old["id"].item()) != str(row["id"]):
        return False
    return all(
        pd.Timestamp(old[col].item()) == pd.Timestamp(row[col]) for col in ("FIREDATE", "FINALDATE")
    )


def select_events(source=SHP, *, scope="marmaris", source_name=None, years=(2021, 2021),
                  provinces=MEDITERRANEAN_PROVINCES, manifest=MANIFEST):
    """Prepare one GeoJSON per event from an EFFIS file or a filtered GeoDataFrame.

    scope "marmaris"/"mugla" with the default years reproduce the original 2021 selection.
    scope "mediterranean" keeps the provinces in `provinces` and names each event
    <province>_<year>_<EFFIS id>, so the four Muğla 2021 fires keep their existing names.
    A GeoJSON that already exists for the same event is reused, not rewritten.
    """
    if scope not in SCOPES: # Select by Marmaris overlap, by Muğla province, or by the coastal province list.
        raise ValueError(f"Choose one of {sorted(SCOPES)}.")
    district = gpd.read_file(ROOT / "reference/marmaris_district.geojson")
    if isinstance(source, gpd.GeoDataFrame):
        fires = source  # Fire records supplied directly by the caller.
        dataset = source_name or "EFFIS GeoDataFrame" # Source label for in-memory data.
    else:
        source = Path(source).expanduser().resolve(strict=True) # Absolute path to the existing input file.
        fires = gpd.read_file(source, mask=district if scope == "marmaris" else None, engine="pyogrio")
        dataset = source_name or source.name
    area = pd.to_numeric(fires["AREA_HA"], errors="coerce")
    dates = parse_dates(fires["FIREDATE"])
    selected = fires.loc[
        fires["COUNTRY"].astype("string").str.strip().str.upper().isin(TURKEY)
        & dates.dt.year.between(*years) & area.gt(1000)
    ].copy()
    if scope == "mugla":
        province = selected["PROVINCE"].astype("string").str.strip().str.casefold()
        selected = selected.loc[province.str.fullmatch(r"mu[ğg?]la", na=False)].copy()
    if scope == "mediterranean":
        selected["province_key"] = selected["PROVINCE"].map(lambda v: province_key(v, provinces))
        selected = selected.loc[selected["province_key"].notna()].copy()
    if selected.empty:
        raise ValueError("No EFFIS events met the selection criteria.")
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
    if "rank" not in selected:
        selected = selected.sort_values("id")
    selected = selected.reset_index(drop=True)
    year = parse_dates(selected["FIREDATE"]).dt.year.astype(str)
    prefix = selected["province_key"] if scope == "mediterranean" else scope
    selected["fire_id"] = prefix + "_" + year + "_" + selected["id"].astype(str)
    selected["geometry_path"] = "data/raw/fires/" + selected.fire_id + ".geojson"
    selected["source_dataset"] = dataset
    manifest_frame = pd.DataFrame(selected.drop(columns=selected.geometry.name))
    manifest = Path(manifest)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    for _, row in selected.iterrows():
        path = ROOT / row.geometry_path
        if path.exists():
            if not _same_event(path, row):
                raise ValueError(f"{path} already holds a different event. Move it before rerunning.")
            continue  # Keep the existing perimeter file of an already-prepared event.
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            output = Path(tmp) / path.name
            selected.loc[[row.name]].drop(columns=["rank", "role", "exclusion"], errors="ignore").to_file(
                output, driver="GeoJSON", index=False
            )
            output.replace(path)
    with TemporaryDirectory(dir=manifest.parent) as tmp:
        output = Path(tmp) / manifest.name
        manifest_frame.to_csv(output, index=False)
        output.replace(manifest)
    return manifest_frame
