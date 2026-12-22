"""Thin band along the whole Bulgarian coast: LAND_KM inland and SEA_KM out to sea from the shoreline.

The viewer paints everything outside this band in the background colour and only requests basemap tiles inside it.
Shoreline: EMODnet DTM (open sea = largest connected z<0 area; lakes count as land) where it exists, a hand-traced
coastline south of 42.10 N and north/east of the DTM (Kaliakra - Durankulak).

Usage:  python scripts/coast_band.py [--land 1.5] [--sea 5]   -> datapack/viewer/coast_band.js
"""
import argparse, json, os
import numpy as np, rasterio
from rasterio import features
from rasterio.transform import from_origin
from scipy import ndimage
from shapely.geometry import shape, mapping

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
OUT = os.path.join(ROOT, "datapack", "viewer", "coast_band.js")
LAT0, LAT1, LON0, LON1 = 41.96, 43.80, 27.30, 28.80
DLAT = 0.001                                  # ~111 m
DLON = DLAT / np.cos(np.radians(43))          # ~111 m at 43 N
# sea polygons (lon, lat) for parts the DTM doesn't cover
SEA_SOUTH = [(28.04, 41.96), (28.032, 41.983), (28.01, 42.02), (27.985, 42.06), (27.94, 42.10), (27.93, 42.13),
             (28.6, 42.13), (28.6, 41.96)]
SEA_NORTH = [(28.16, 43.405), (28.22, 43.42), (28.34, 43.405), (28.47, 43.36), (28.50, 43.40), (28.55, 43.45),
             (28.585, 43.49), (28.615, 43.54), (28.60, 43.57), (28.575, 43.63), (28.565, 43.69), (28.585, 43.74),
             (28.60, 43.80), (28.8, 43.80), (28.8, 43.30), (28.40, 43.30)]


def main(land_km, sea_km):
    w, h = int((LON1 - LON0) / DLON), int((LAT1 - LAT0) / DLAT)
    tr = from_origin(LON0, LAT1, DLON, DLAT)
    sea = np.zeros((h, w), bool)
    dtm_ok = np.zeros((h, w), bool)
    r = rasterio.open(os.path.join(ROOT, "data", "raw", "emodnet_bathymetry", "bg_coast_dtm_mean.tif"))
    z = np.full((h, w), np.nan, np.float32)
    rasterio.warp.reproject(r.read(1).astype(np.float32), z, src_transform=r.transform, src_crs=r.crs,
                            dst_transform=tr, dst_crs=r.crs, dst_nodata=np.nan, resampling=rasterio.warp.Resampling.bilinear)
    dtm_ok = np.isfinite(z)
    lon = LON0 + (np.arange(w) + 0.5) * DLON
    lat = LAT1 - (np.arange(h) + 0.5) * DLAT
    dtm_ok &= ~((lat[:, None] > 43.30) & (lon[None, :] > 28.44))   # DTM edge near Kaliakra: use the traced coast
    manual = features.rasterize([({"type": "Polygon", "coordinates": [SEA_SOUTH + SEA_SOUTH[:1]]}, 1),
                                 ({"type": "Polygon", "coordinates": [SEA_NORTH + SEA_NORTH[:1]]}, 1)],
                                out_shape=(h, w), transform=tr).astype(bool)
    sea = np.where(dtm_ok, z < 0, manual)
    sea |= ~dtm_ok & (lat[:, None] > 42.12) & (lat[:, None] < 43.31)   # east of the DTM (open sea)
    comp, _ = ndimage.label(sea)
    size = np.bincount(comp.ravel()); size[0] = 0
    sea = comp == size.argmax()
    px_km = DLAT * 111.0
    d_land = ndimage.distance_transform_edt(~sea) * px_km   # distance from sea, on land
    d_sea = ndimage.distance_transform_edt(sea) * px_km     # distance from land, at sea
    band = np.where(sea, d_sea <= sea_km, d_land <= land_km)
    band[:, :] &= ((lat[:, None] >= 41.975) & (lat[:, None] <= 43.76))  # Rezovo to just past Durankulak
    band = ndimage.binary_opening(ndimage.binary_closing(band, iterations=3), iterations=2)
    comp, _ = ndimage.label(band)
    size = np.bincount(comp.ravel()); size[0] = 0
    band = comp == size.argmax()
    band = ndimage.binary_fill_holes(band)
    geom = max((shape(g) for g, v in features.shapes(band.astype(np.uint8), transform=tr) if v == 1), key=lambda g: g.area)
    geom = geom.simplify(0.0015, preserve_topology=True)
    ring = [[round(y, 4), round(x, 4)] for x, y in geom.exterior.coords]
    strip = []                                               # basemap request boxes, 0.05 deg tall
    for y0 in np.arange(41.95, 43.80, 0.05):
        rows = (lat >= y0) & (lat < y0 + 0.05)
        cols = np.nonzero(band[rows].any(0))[0]
        if len(cols):
            strip.append([round(lon[cols[0]] - DLON, 4), round(y0, 3), round(lon[cols[-1]] + DLON, 4), round(y0 + 0.05, 3)])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write("window.BAND = " + json.dumps(dict(ring=ring, strip=strip, land_km=land_km, sea_km=sea_km)) + ";\n")
    print(f"band: {len(ring)} points, {len(strip)} strip boxes, {band.sum() * px_km ** 2:.0f} km2 -> {OUT}")


if __name__ == "__main__":
    import rasterio.warp
    ap = argparse.ArgumentParser()
    ap.add_argument("--land", type=float, default=1.5, help="km inland from the shore")
    ap.add_argument("--sea", type=float, default=5.0, help="km out to sea from the shore")
    a = ap.parse_args()
    main(a.land, a.sea)
