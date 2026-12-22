# Research data and attribution

The commands in the [reproduction guide](reproduction.md) expect the following directory layout. Obtain research inputs directly from their providers or request the archived study inputs from the contributors. Record the source version, download date, bounding box, and any transformations used.

| Input | Where to obtain it | Local path |
| --- | --- | --- |
| Sentinel-2 L2A time series | Contains modified Copernicus Sentinel data. `fetch_s2_series.py` accesses the [Earth Search catalog](https://earth-search.aws.element84.com/v1). The separate `fetch_s2.py` workflow uses [Copernicus Data Space](https://dataspace.copernicus.eu/). | `datapack/<area>_<period>/` |
| Bulgarian *Zostera* polygons | Berov et al., [Seagrass mapping along the Bulgarian Black Sea coast](https://doi.org/10.17882/79590). Use the `Zostera_Bulgaria_IBER-BAS_v2` layer. | `data/processed/zostera_bulgaria.geojson` |
| Bulgarian habitat survey BG004003 | [EMODnet Seabed Habitats survey archive](https://files.emodnet-seabedhabitats.eu/data/EMODnetSBHsurvey_BG004003.zip) | `data/processed/emodnet_bg004003.geojson` |
| Depth rasters | [EMODnet Bathymetry](https://emodnet.ec.europa.eu/en/bathymetry), mean DTM as GeoTIFF | `data/raw/emodnet_bathymetry/bg_coast_dtm_mean.tif` and, for full-coast processing, `bg_coast_full_dtm_mean.tif` in the same directory |
| Substrate polygons | [EUSeaMap 2025, EMODnet Seabed Habitats](https://emodnet.ec.europa.eu/en/seabed-habitats), fetched by `fetch_euseamap.py` | `data/raw/euseamap/<area>.geojson` |
| Baltic reference points, optional for baselines | Kuhwald et al., [Baltic Sea habitat calibration and validation data](https://zenodo.org/records/5212257). The Baltic points are training-only inputs for v3b. | `external/kuhwald_baltic/extracted/habitat_calval/habitat_calval_points_AC.gpkg` |
| Ports and water polygons | [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), queried via Overpass by `build_exclude.py` | `data/raw/osm/` |
| Environmental indicators | [Copernicus Marine Service](https://marine.copernicus.eu/). The product and variable IDs are set in `scripts/health_history/`. | Generated `history.js` and associated files in a local viewer |
| Satellite background for research maps | [EOX Sentinel-2 cloudless](https://s2maps.eu/) | `datapack/base_cache/` |

Use the source CRS from each shapefile’s `.prj` and export vectors to EPSG:4326. Keep the original attributes, including `NAME` and `groundtrth` in the *Zostera* layer. With GDAL installed, run the following for each source, substituting the unpacked shapefile path and the corresponding output name:

```bash
mkdir -p data/processed
ogr2ogr -f GeoJSON -t_srs EPSG:4326 data/processed/zostera_bulgaria.geojson path/to/Zostera_Bulgaria_IBER-BAS_v2.shp
```

In PowerShell, use `New-Item -ItemType Directory -Force data/processed` for the directory.

Request the mean DTM for latitude 42.10–43.50° N and longitude 27.40–28.45° E for the study areas. For the extended coastal pack, use 41.90–43.85° N and 27.40–28.80° E. An example study-area WCS request:

```bash
curl -fL 'https://ows.emodnet-bathymetry.eu/wcs?service=WCS&version=2.0.1&request=GetCoverage&coverageId=emodnet__mean&subset=Lat(42.10,43.50)&subset=Long(27.40,28.45)&format=image/tiff' -o data/raw/emodnet_bathymetry/bg_coast_dtm_mean.tif
```

Create the destination directory first. On Windows PowerShell, call `curl.exe`. The WCS serves the current product. Use the archived study raster for an exact comparison.

The Earth Search workflow needs no Sentinel Hub keys. If using the alternate Sentinel Hub workflow, copy [`.env.example`](../.env.example) to `.env` and set your own credentials locally.

## Sharing research products

Follow the current terms and attribution requirements of each provider before redistributing source or derived data. In particular, ask the provider to confirm which terms govern the SEANOE archive before sharing processed meadow layers. The committed demo fixtures were created for this repository and use illustrative geometry and water-condition values.
