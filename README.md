# TopoMapAgent

TopoMapAgent refines an initial road graph using imagery and optional trajectory evidence. This source tree includes the cluster workflow and the unified APLS and TOPO-F1 evaluator. It excludes private data, prediction maps, API credentials, experiment logs, and historical runs.

The TopoMapAgent implementation is in `topomap_agent/`. The road graph environment and prompts are in `topomap_environment/` and `topomap_prompts/`. Runtime overrides use the `TOPOMAP_` prefix, including `TOPOMAP_CONFIG_PROFILE` and `TOPOMAP_TRAJ_USAGE_MODE`.

## Setup

Use Python 3.10 and a GIS environment with GDAL and matching Python bindings. The versions in `requirements.txt` come from the development environment.

    python -m pip install -r requirements.txt

Copy `utils/config.example.yaml` to `utils/config.yaml`. Edit only the local copy, which Git ignores. Use plain UTF-8 YAML without Python-specific tags.

1. Set `Qwen.API_BASE` to your OpenAI-compatible API base URL and `Qwen.API_KEY` to your key. Replace both placeholders with literal values. The workflow uses one Qwen client, including for optional review and reflection. The example uses `qwen3-vl-plus`, a temperature of 0.2 and a maximum of 4096 output tokens.
2. Set `MAP_SHP_PATH` to a road shapefile with 2D LineStrings in longitude and latitude (EPSG:4326). Set `RS_IMG.full_img_path` to the aligned image and `RS_IMG.global_bound` to a quoted string in the order `min_lon,max_lon,min_lat,max_lat`.
3. With `use_traj: true`, set `TRAJ_DATA_DIR` to a folder of comma-separated `.txt` files (latitude in column 2, longitude in column 3, lines starting with `#` separate trajectories). Set `RS_IMG.full_traj_img_path` to an aligned trajectory image with the same dimensions and extent as the satellite image. For imagery alone, set `use_traj: false`.
4. Use a distinct `CURRENT_SET` and `TRAJ_CACHE_DIR` for each dataset. Use only trusted configurations and caches.

With trajectory flow and the surface precheck enabled, Step 2 uses `PROMPT_MONTAGE` (T3) from `topomap_prompts/road_prompts.py` for both geometric-only and mixed candidate pools. It receives the fixed Step 1 labels, candidate and trajectory evidence, and separate satellite and trajectory panels. Image-only and one-step runs keep their own prompts.

## Run

From the repository root, run the following command after configuring the data and Qwen. The workflow can send image patches and trajectory evidence to an external model and incur API charges. Only use data approved for the chosen services.

    python llm_map_react_reflexion.py

Run artifacts are written under topomap_environment/output/. The example disables the optional critic.

Images are sent inline by default. External storage requires explicit opt-in via TOPOMAP_IMAGE_BACKEND. For TOS, install tos and set TOS_ENDPOINT, TOS_REGION, TOS_BUCKET, TOS_ACCESS_KEY and TOS_SECRET_KEY. For MinIO, install minio and set MINIO_ENDPOINT, MINIO_BUCKET, MINIO_ACCESS_KEY and MINIO_SECRET_KEY. For S3, install boto3 and set S3_ENDPOINT, S3_REGION, S3_BUCKET, S3_ACCESS_KEY and S3_SECRET_KEY. Use a private bucket and short-lived access credentials.

## Evaluation

Show the available command-line options with the following command.

    python metrics/evaluate_unified.py --help

Run the unified evaluator with your own manifest and a new output directory:

    python metrics/evaluate_unified.py --manifest cases.json --output-dir outputs/evaluation

This checkout includes a subset of [TPTK](tptk/README.md) under its [MIT license](tptk/LICENSE). Original attributions are retained in the source files.
