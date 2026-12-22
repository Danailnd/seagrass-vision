"""Study areas along the Bulgarian coast, one data pack per area (lon/lat boxes, EPSG:4326).

Order matters: where boxes overlap, the area listed first owns the pixels (later areas mark them 255 / unknown).
split: whole regions are held out, so val/test measure the model on a stretch of coast it has never seen.
  1 train, 2 val, 3 test
"""
AREAS = {
    #            lon0    lat0    lon1    lat1                 dive-verified meadows (Berov 2022 + EMODnet)
    "sozopol":  dict(bbox=(27.60, 42.38, 27.76, 42.46), split=2),   # Vromos, Gradina, Zlatna ribka, Konski zaliv, Raiski zaliv
    "burgas":   dict(bbox=(27.435, 42.415, 27.66, 42.58), split=1),  # Sarafovo, Pomorie, Pomorie_E, Poda, Otmanli x4
    "nesebar":  dict(bbox=(27.654, 42.621, 27.882, 42.723), split=3),  # Sveti Vlas x4, Ravda x4
    "ropotamo": dict(bbox=(27.72, 42.30, 27.80, 42.36), split=1),   # Ropotamo
    "tsarevo":  dict(bbox=(27.82, 42.14, 27.90, 42.20), split=1),   # Tzarevo x3
    "kavarna":  dict(bbox=(28.32, 43.38, 28.40, 43.44), split=1),   # Kavarna (map_method = satellite, groundtrth = yes)
}
DEPTH = "data/raw/emodnet_bathymetry/bg_coast_dtm_mean.tif"

# Whole-coast boxes (scripts/coast_boxes.json) join AREAS only when SEAGRASS_COAST=1, so training scripts that walk
# AREAS never pick them up. They come after the labelled areas: those keep ownership where boxes overlap.
import os as _os
if _os.environ.get("SEAGRASS_COAST") == "1":
    import json as _json
    _cb = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "coast_boxes.json")
    for _k, _v in _json.load(open(_cb)).items():
        AREAS[_k] = dict(bbox=tuple(_v["bbox"]), split=0)
    DEPTH = "data/raw/emodnet_bathymetry/bg_coast_full_dtm_mean.tif"   # same EMODnet DTM, Lat 41.90-43.85 Long 27.40-28.80
