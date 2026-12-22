# Seagrass Vision

Seagrass Vision is a research toolkit for mapping seagrass along Bulgaria’s Black Sea coast from Sentinel-2 time series. It includes the training and evaluation pipeline, an interactive map for exploring predicted meadows over time, and a water-condition index for examining environmental pressures near meadows.

## Try the viewer

With Python 3.11 or newer, run this from the repository root.

```bash
python scripts/serve.py --demo
```

Open [http://127.0.0.1:8766](http://127.0.0.1:8766). Pick a month and click a meadow outline to see the indicators behind its health index. The demo uses three months of synthetic outlines and water-condition records. It needs no Python packages, credentials, or model weights. The browser loads Leaflet from a CDN.

## Research workflow

| Part | Code and instructions |
| --- | --- |
| Sentinel-2 acquisition, labels and preprocessing | [Data sources and layout](docs/data-sources.md) |
| Random forest and U-Net baselines, Sat-JEPA training, temporal segmentation and held-out evaluation | [Reproduction guide](docs/reproduction.md) |
| Interactive map, tile server and health-monitoring module | [Frontend guide](docs/frontend.md) |
| Local annotation tool | [Labeling workflow](docs/frontend.md#local-annotation-tool) |

The evaluation holds out Burgas, Nesebar, and Sozopol in turn and uses synthetic meadow changes to test the models’ response to additions and losses. The coastal map is an inference product. Survey coverage varies by location. The health index summarizes light, temperature, oxygen, and phytoplankton pressures associated with stress in seagrass. It does not directly measure the condition of the plants.

## Data and reuse

The [data guide](docs/data-sources.md) identifies providers, required files and attribution. Contact the contributors about code reuse and access to the original research inputs, trained weights, production map layers, or manuscript.

## Credits

- **Danail Dimitrov** built the app and frontend.
- **Emir Halid** developed and trained the segmentation models.
- **Daniel** developed the health-monitoring module.

See [contributors](CONTRIBUTORS.md) and [repository instructions](AGENTS.md).
