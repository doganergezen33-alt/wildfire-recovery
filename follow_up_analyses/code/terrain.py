from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[2]          # repository root
WORK = ROOT / "follow_up_analyses" / "work"; WORK.mkdir(exist_ok=True)  # intermediate files
# Terrain per analysis cell from Copernicus DEM GLO-30 (static, pre-fire information).
import glob, math, numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio.merge import merge
from rasterio.features import geometry_mask
META = str(ROOT / "data" / "metadata")
URL = "/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM/Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM.tif"
rows = []
with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
    for path in sorted(glob.glob(f"{META}/*/analysis_cells.geojson")):
        cells = gpd.read_file(path).to_crs("EPSG:4326")
        minx, miny, maxx, maxy = cells.total_bounds; pad = 0.002
        b = (minx - pad, miny - pad, maxx + pad, maxy + pad)
        srcs = [rasterio.open(URL.format(lat=la, lon=lo))
                for la in range(math.floor(b[1]), math.floor(b[3]) + 1) for lo in range(math.floor(b[0]), math.floor(b[2]) + 1)]
        dem, tr = merge(srcs, bounds=b); dem = dem[0].astype("float64"); [s.close() for s in srcs]
        lat0 = (b[1] + b[3]) / 2
        dx = abs(tr.a) * 111320 * math.cos(math.radians(lat0)); dy = abs(tr.e) * 110540
        gy, gx = np.gradient(dem, dy, dx)            # rows go north->south, so gy is -dz/dnorth
        slope = np.degrees(np.arctan(np.hypot(gx, gy)))
        northness = -gy / np.maximum(np.hypot(gx, gy), 1e-9)   # +1 = slope faces north
        for _, c in cells.iterrows():
            m = ~geometry_mask([c.geometry], dem.shape, tr, all_touched=True)
            rows.append({"fire_id": c.fire_id, "cell_id": c.cell_id, "elev_m": dem[m].mean(),
                         "slope_deg": slope[m].mean(), "northness": northness[m].mean()})
        print(path.split("/")[-2], dem.shape, f"elev {dem.min():.0f}-{dem.max():.0f}", flush=True)
pd.DataFrame(rows).to_csv(str(WORK) + "/terrain_cells.csv", index=False)
