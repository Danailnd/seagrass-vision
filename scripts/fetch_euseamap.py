"""Download EUSeaMap 2025 substrate features from EMODnet for study areas or coast boxes."""
import argparse
import json, os, urllib.parse, urllib.request

from areas import AREAS
from coast_boxes import load as load_coast

WFS = "https://ows.emodnet-seabedhabitats.eu/geoserver/emodnet_view/wfs"
OUT = os.path.join("data", "raw", "euseamap")


def main():
    coast = load_coast()
    boxes = {**AREAS, **coast}
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--coast", action="store_true", help="download all coast boxes (default)")
    mode.add_argument("--areas", nargs="+", choices=list(boxes))
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for area in args.areas or coast:
        x0, y0, x1, y1 = boxes[area]["bbox"]
        f = os.path.join(OUT, f"{area}.geojson")
        if os.path.exists(f):
            continue
        q = dict(service="WFS", version="1.1.0", request="GetFeature", typeName="emodnet_view:eusm2025_eunis2007_full",
                 outputFormat="application/json", srsName="EPSG:4326", bbox=f"{x0},{y0},{x1},{y1},EPSG:4326")
        data = urllib.request.urlopen(WFS + "?" + urllib.parse.urlencode(q), timeout=1200).read()
        n = len(json.loads(data)["features"])
        open(f, "wb").write(data)
        print(f"{f}: {n} polygons, {len(data) / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
