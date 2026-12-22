"""Fetch raw Sentinel-2 L2A bands for one area and date from Copernicus Data Space (Sentinel Hub API).

Output: data/raw/s2/<area>_<date>.tif  (UINT16 reflectance x10000, bands below, deflate-compressed)
        data/raw/s2/<area>_<date>_preview.png  (seabed-stretched RGB, same look as scripts/seabed_evalscript.js)

Usage:  .venv/Scripts/python scripts/fetch_s2.py                       (Sozopol Bay, 2025-09-20)
        .venv/Scripts/python scripts/fetch_s2.py --area burgas --date 2019-05-15
Needs SH_CLIENT_ID / SH_CLIENT_SECRET in .env (see .env.example).
"""
import argparse, os, sys
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from dotenv import load_dotenv
from sentinelhub import (SHConfig, BBox, CRS, DataCollection, MimeType, MosaickingOrder,
                         SentinelHubRequest, bbox_to_dimensions)

# lon_min, lat_min, lon_max, lat_max (WGS84)
AREAS = {
    "sozopol": (27.60, 42.38, 27.76, 42.46),   # Sozopol Bay: Gradina, Zlatna ribka, Konski zaliv, Kavaci
    "burgas":  (27.44, 42.32, 27.90, 42.72),   # whole Burgas Bay incl. Pomorie, Sarafovo, Ravda, Sv. Vlas
}
BANDS = ["B01", "B02", "B03", "B04", "B05", "B08", "B11", "B12", "SCL"]  # SCL = scene classification (clouds etc.)

EVALSCRIPT = """//VERSION=3
function setup() {
  return {input: [{bands: %s, units: "DN"}],
          output: {bands: %d, sampleType: "UINT16"}};
}
function evaluatePixel(s) { return [%s]; }
""" % (str(BANDS).replace("'", '"'), len(BANDS), ", ".join("s." + b for b in BANDS))


def config():
    load_dotenv()
    cfg = SHConfig()
    cfg.sh_client_id = os.getenv("SH_CLIENT_ID", "")
    cfg.sh_client_secret = os.getenv("SH_CLIENT_SECRET", "")
    cfg.sh_base_url = "https://sh.dataspace.copernicus.eu"
    cfg.sh_token_url = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
    if not cfg.sh_client_id or not cfg.sh_client_secret:
        sys.exit("Missing SH_CLIENT_ID / SH_CLIENT_SECRET in .env (copy .env.example).")
    return cfg


def stretch(v, lo, hi):  # same stretch + gamma as seabed_evalscript.js
    return np.clip((v - lo) / (hi - lo), 0, 1) ** 0.6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", default="sozopol", choices=AREAS)
    ap.add_argument("--date", default="2025-09-20")
    ap.add_argument("--res", type=int, default=10, help="pixel size in metres")
    a = ap.parse_args()

    cfg = config()
    s2 = DataCollection.SENTINEL2_L2A.define_from("s2l2a_cdse", service_url=cfg.sh_base_url)
    bounds = AREAS[a.area]
    bbox = BBox(bounds, crs=CRS.WGS84)
    w, h = bbox_to_dimensions(bbox, resolution=a.res)
    print(f"{a.area} {a.date}: {w}x{h} px at ~{a.res} m")

    req = SentinelHubRequest(
        evalscript=EVALSCRIPT,
        input_data=[SentinelHubRequest.input_data(data_collection=s2, time_interval=(a.date, a.date),
                                                  mosaicking_order=MosaickingOrder.LEAST_CC)],
        responses=[SentinelHubRequest.output_response("default", MimeType.TIFF)],
        bbox=bbox, size=(w, h), config=cfg)
    arr = req.get_data()[0]  # (h, w, bands) uint16
    if arr.max() == 0:
        sys.exit("No data for that date (no Sentinel-2 pass, or outside the swath). Pick a date with a box in the Copernicus Browser calendar.")

    os.makedirs("data/raw/s2", exist_ok=True)
    out = f"data/raw/s2/{a.area}_{a.date}.tif"
    with rasterio.open(out, "w", driver="GTiff", width=w, height=h, count=len(BANDS), dtype="uint16",
                       crs="EPSG:4326", transform=from_bounds(*bounds, w, h),
                       compress="deflate", predictor=2) as dst:
        for i, b in enumerate(BANDS):
            dst.write(arr[:, :, i], i + 1)
            dst.set_band_description(i + 1, b)

    # preview: land/cloud (B08 > 0.06) grey, water stretched to the dark seabed range
    r = arr[:, :, BANDS.index("B04")] / 1e4; g = arr[:, :, BANDS.index("B03")] / 1e4
    bl = arr[:, :, BANDS.index("B02")] / 1e4; nir = arr[:, :, BANDS.index("B08")] / 1e4
    rgb = np.stack([stretch(r, 0, .04), stretch(g, 0, .07), stretch(bl, 0, .08)])
    rgb[:, nir > 0.06] = 0.85
    prev = out.replace(".tif", "_preview.png")
    with rasterio.open(prev, "w", driver="PNG", width=w, height=h, count=3, dtype="uint8") as dst:
        dst.write((rgb * 255).astype("uint8"))

    scl = arr[:, :, BANDS.index("SCL")]
    cloud = np.isin(scl, [3, 8, 9, 10]).mean() * 100  # cloud shadow, cloud medium/high, cirrus
    print(f"saved {out} ({os.path.getsize(out) / 1e6:.1f} MB), preview {prev}; cloud/shadow {cloud:.1f} %")


if __name__ == "__main__":
    main()
