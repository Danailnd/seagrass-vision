# Viewer and annotation tools

## Interactive map

Start the synthetic demo from the repository root with `python scripts/serve.py --demo`. The app uses plain HTML, CSS and JavaScript with Leaflet. Edit [the frontend](../scripts/viewer/index.html) and reload the page. The demo shows the timeline, outlines and health cards using illustrative inputs.

| Path | Purpose |
| --- | --- |
| `scripts/viewer/index.html` | Map, layer controls, month picker and meadow cards |
| `scripts/viewer/health/engine.js` | Weekly and monthly health-index calculations |
| `scripts/serve.py` | Local HTTP server, tile cache, and `/api/health` and `/api/stats` |
| `demo_data/viewer/` | Synthetic metadata, outlines and health inputs |
| `scripts/health_history/` | Historical environmental inputs and site processing |
| `scripts/combined/`, `demo_viewer/` | Earlier viewers with their own data requirements |

### Research layers

Generate the research layers using the [reproduction guide](reproduction.md), then run:

```bash
python scripts/serve.py --viewer-data datapack/viewer
```

The viewer reads `tiles/steps.js` for the month list and configuration, and `tiles/objects/index.json` for the GeoJSON window associated with each month. Raster tiles and the EOX background are used when viewing research layers. The server listens on localhost by default.

For health cards, supply authorized site definitions as `health/sites.js` in the viewer data directory or as a local file in `scripts/viewer/health/`. The demo site schema is in [sites.js](../demo_data/viewer/health/sites.js). The historical builder reads the local `scripts/viewer/health/sites.js` and queries the configured Copernicus Marine products. It writes `history.js` in the same directory. With Node.js 20 or newer:

```bash
node scripts/health_history/build_history.mjs --from 2018-01-01 --to 2025-12-31
```

Other health files provide optional site extensions, snapshots, pressures and trends. The original monitoring site inventory and derived time series are separate research inputs. Keep the synthetic fixture separate from any local research layers.

## Local annotation tool

The annotation tool uses the three-model static ensemble in `datapack/best_map/`. Prepare the U-Net and Sat-JEPA outputs in the [reproduction guide](reproduction.md), and run `python scripts/unet_train.py --arch swinmlp --surf` for the composite Swin-MLP output. Build the task and timeline assets into the server’s data directory:

```bash
python scripts/build_best_map.py
python scripts/meadow_objects.py --best
python label_app/tools/precompute.py label_app/data
python label_app/tools/images.py label_app/data
python label_app/server.py --host 127.0.0.1 --port 8770
```

Open [http://127.0.0.1:8770](http://127.0.0.1:8770). The tool is for trusted local use and has no authentication. It writes submissions under `label_app/labels/`. Use `python label_app/tools/export.py` to export the annotations.
