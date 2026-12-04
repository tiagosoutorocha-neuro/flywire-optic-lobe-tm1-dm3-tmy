# data/

Raw FlyWire FAFB v783 files are downloaded here by `notebooks/00_setup_and_data.ipynb` and are **not**
tracked by git (see `.gitignore`).

| File | Source |
|---|---|
| `visual_neuron_types.csv.gz`, `column_assignment.csv.gz`, `neurons.csv.gz`, `connections_princeton*.csv.gz` | FlyWire Codex, public bucket `storage.googleapis.com/flywire-data/codex/data/fafb/783` (mirror: Zenodo 17030629) |
| `sk_lod1_783_healed_ds2.parquet` (5.4 GB) | Zenodo 10877326 — https://zenodo.org/records/10877326 |

`processed/` holds the cached circuit (Parquet) built by notebook 00.
