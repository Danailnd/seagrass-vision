# Training and evaluation

Run the commands below from the repository root. Start with the [data guide](data-sources.md). The study workflow downloads and writes large geospatial datasets. Use a separate disk or workspace if needed.

## 1. Set up Python

Use Python 3.11 or 3.12. Create a virtual environment and use its Python for subsequent commands.

```bash
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# Windows PowerShell
# .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Install [PyTorch](https://pytorch.org/get-started/locally/) for your platform. The composite builder can use a CPU build. The U-Net, Sat-JEPA and temporal training scripts target CUDA with bfloat16 support.

## 2. Prepare the three survey areas

The following assumes the two WGS84 survey inputs and study-area depth raster are already in place.

```bash
python scripts/fetch_all.py --areas burgas sozopol nesebar --periods 2017_2020 --no-build
python scripts/build_labels.py burgas sozopol nesebar
python scripts/fetch_euseamap.py --areas burgas sozopol nesebar
python scripts/build_surf.py
python scripts/preprocess.py burgas sozopol nesebar
python scripts/composites.py burgas sozopol nesebar
```

For the coastal prediction workflow, generate exclusion masks with `build_exclude.py` after building labels and before preprocessing. The exclusion builder queries live OpenStreetMap and modifies the water mask. Exact replication requires the archived inputs and exclusion masks.

## 3. Train the baselines

```bash
python scripts/rf_baseline.py
python scripts/rf_experiments.py --maps
python scripts/unet_train.py --surf
python scripts/seg_eval.py
```

`seg_eval.py` summarizes the model outputs present in `datapack/`. Leave one entire survey area out in each fold. Label rasters use 0 for deep water, 1 for other shallow seabed, 2 for seagrass and 255 for unknown.

## 4. Train the temporal model

The Sat-JEPA integration requires the team’s authorized `jepa_cls` checkout. It must provide `sat/model.py`, `sat/train.py` and `exp.py`, which exports `visreg`. Place the checkout at `third_party/jepa_cls` or set the `JEPA_CLS_DIR` environment variable to its directory. Ask the contributors for the study revision and pretrained fold checkpoints for an exact run.

The temporal model starts from the Swin-MLP/conv-head Sat-JEPA fold models. This command builds the matching architecture and writes the expected checkpoint filenames:

```bash
python scripts/jepa_plus_train.py --clean --crop 64 --bs 32 --encoder swinmlp --head conv --surf --out datapack/model_jepa_plus_v2_swinmlp_convhead_surf
```

For the v3b recipe, convert the Baltic points using `python scripts/external_groundtruth.py external`. With each bounding box from `external/groundtruth/baltic_areas.json`, run `fetch_s2_series.py` with `--aoi baltic1_2017_2020` or `baltic2_2017_2020`, `--bbox WEST SOUTH EAST NORTH`, `--dates 2018-01-01/2020-12-31`, and `--epsg 32632`. Then build the training-only labels and preprocess those areas.

```bash
python scripts/build_baltic_labels.py baltic1 baltic2
python scripts/preprocess.py baltic1 baltic2
python scripts/temporal_train.py train --tag F3b --murk_p 0.5 --erase_p 0.35 --bs 8 --T 32 --steps 8000 --extra baltic1 baltic2
python scripts/temporal_train.py predict --tag F3b --depth_cap 7
python scripts/prior_eval.py --tags F3b
python scripts/synth_change.py --areas sozopol nesebar
python scripts/temporal_train.py predict --tag F3b --depth_cap 7 --synth --areas sozopol nesebar
python scripts/change_eval.py --runs w365_temporalF3b_d7
```

For the separate synthetic change experiment, see `synth_change.py` for the controlled imagery edits and `change_eval.py` for the scoring. The temporal model’s training-time augmentation and the controlled change test are separate parts of the workflow.

## 5. Generate viewer layers

For production mapping, train on all three survey areas. The study averaged two seeds, applied a 7 m prediction depth cap, and then used a known-meadow prior. This example builds viewer layers for the three survey areas. To extend to the coast, use `fetch_all.py --coast` for the desired periods, set `SEAGRASS_COAST=1`, prepare the selected coast boxes with the full-coast DTM, and include those boxes in prediction and tile generation.

```bash
python scripts/temporal_train.py train --tag F3b --murk_p 0.5 --erase_p 0.35 --bs 8 --T 32 --steps 8000 --extra baltic1 baltic2 --all --seed 0
python scripts/temporal_train.py train --tag F3b_s1 --murk_p 0.5 --erase_p 0.35 --bs 8 --T 32 --steps 8000 --extra baltic1 baltic2 --all --seed 1
python scripts/temporal_train.py predict --tag F3b --use_all --ens F3b_s1 --depth_cap 7 --areas burgas sozopol nesebar
python scripts/prior_map.py --run w365_temporalF3b_all_d7 --areas burgas sozopol nesebar
python scripts/meadow_objects.py --run w365_temporalF3b_all_d7_prior
python scripts/build_tiles.py burgas sozopol nesebar --sg_src timeseries_rolling/w365_temporalF3b_all_d7_prior
python scripts/build_raw_tiles.py burgas sozopol nesebar
python scripts/build_land_tiles.py burgas sozopol nesebar
python scripts/build_objects_layer.py --run w365_temporalF3b_all_d7_prior
python scripts/serve.py --viewer-data datapack/viewer
```

See the [frontend guide](frontend.md) for optional environmental layers. Exact reruns depend on the archived scene selection, data versions, checkpoints and execution environment. This checkout includes the pipeline source and synthetic viewer inputs.
