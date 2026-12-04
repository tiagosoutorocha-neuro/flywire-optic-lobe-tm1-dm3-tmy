# Does wiring predict function? Structural receptive fields and the limits of a connectome in the *Drosophila* Tm1 → Dm3 → TmY circuit

**Tiago Rocha** · Universidade Estadual da Paraíba (UEPB) · NeuroComp / NUTES
ORCID [0009-0003-0287-1336](https://orcid.org/0009-0003-0287-1336) · Code: [tiagosoutorocha-neuro/flywire-optic-lobe-tm1-dm3-tmy](https://github.com/tiagosoutorocha-neuro/flywire-optic-lobe-tm1-dm3-tmy)

![Python](https://img.shields.io/badge/python-3.11%2B-blue) ![License](https://img.shields.io/badge/license-MIT-green) ![Data](https://img.shields.io/badge/data-FlyWire%20FAFB%20v783-orange)

> A reproducible computational study. Every number and figure in this document is generated from the code in
> this repository ([Supplementary S1](#s1-how-to-reproduce-this-study) explains how to rebuild it from scratch).


## Abstract

Connectomes map every synapse of a brain, but how much of a neuron's function can be read from its wiring alone remains open. We modelled a visual circuit of the *Drosophila* optic lobe from the FlyWire whole-brain connectome (FAFB v783): 775 Tm1 input neurons, 1,276 Dm3 interneurons and 2,598 TmY neurons of 12 types in the right optic lobe. As a directed graph weighted by synapse counts, the circuit is strongly one-way (asymmetry index 0.93; 8.2% reciprocated connections), with 47% of synapses flowing Tm1 → Dm3 → TmY; these values vary with the synapse threshold. Against a null model preserving cell types and degrees, 7 of 7 motifs were over-represented, including the feedforward loop Tm1 → Dm3 → TmY with a direct Tm1 → TmY shortcut (z = 278.9). Projecting each neuron's Tm1 inputs onto the hexagonal retinotopic lattice predicted the orientation axis of 6 of 6 key cell types as anticipated by theory (Seung, 2024), with high within-type consistency (median R = 0.90). In a connectome-constrained model, treating glutamate as inhibitory changed the median orientation selectivity index by +0.08 to +0.24, while the preferred axis moved by at most 2°. Wiring predicts *what* orientation a neuron prefers, but not *how selective* it is.

## 1. Introduction

The FlyWire consortium reconstructed the complete brain of an adult female *Drosophila melanogaster* from electron
microscopy, with about 140,000 neurons and their synapses (Dorkenwald et al., 2024; Schlegel et al., 2024). The visual
system accounts for most of these neurons and was typed exhaustively (Matsliah et al., 2024). Such wiring diagrams invite
a direct question: **how much of what a neuron computes can be inferred from its connections alone?**

The optic lobe is a favourable test case because it is organised in retinotopic columns. Each **Tm1** neuron occupies one
column, so the set of Tm1 cells that contact a downstream neuron defines a region of visual space. Seung (2024) used this
logic to predict that **Dm3** interneurons and their **TmY** targets pool Tm1 inputs along lines of the hexagonal lattice
and should therefore prefer oriented stimuli: Dm3p, Dm3q and Dm3v along the p, q and v axes, and TmY4, TmY9q and TmY9q⊥
along the h, q and q⊥ axes.

This study rebuilds that circuit as a graph, tests its organisation against null models, re-derives the predicted
orientation preferences with explicit statistical tests, and asks what the connectome cannot tell us, namely the sign
(excitatory or inhibitory) of each synapse.

### Research questions

| | Question |
|---|---|
| **RQ1** | How can the circuit be mapped as a directed graph and an asymmetric connectivity matrix, with the number of physical synaptic contacts as edge weight? |
| **RQ2** | Which network motifs occur more often than in randomised (null) networks? |
| **RQ3** | Can a neuron's preferred orientation be estimated only from the spatial distribution of its strongest inputs? |
| **RQ4** | How does knowing synapse counts, but not synaptic sign, limit functional inference? |

![Figure 1](docs/figures/panel_1_problem.png)

*Figure 1. The central hypothesis. Each dot is one Tm1 neuron, i.e. one column of the eye. A Dm3 neuron that pools Tm1 cells aligned along a lattice axis would respond best to a line with that orientation.*


## 2. Methods

**Data.** FlyWire FAFB v783 public release: cell types of visual neurons and column assignments (Matsliah et al., 2024),
predicted neurotransmitters (Eckstein et al., 2024), the unthresholded connection table (Princeton synapse detection) and neuron skeletons
(Zenodo 10877326). Analyses use the right optic lobe, where visual types are annotated.

**Graph (RQ1).** The connectivity matrix is **W**[i, j] = number of synapses from neuron *i* (presynaptic, row) to
*j* (postsynaptic, column), summed over neuropils. The main graph keeps pairs with ≥ 5 synapses. We report
density, reciprocity, the asymmetry index ‖W − Wᵀ‖ / ‖W + Wᵀ‖ (0 = symmetric, 1 = fully one-way), the fraction of
synapses following the Tm1 → Dm3 → TmY direction, and the sensitivity of all metrics to thresholds of
1–10 synapses.

**Motifs (RQ2).** Reciprocal pairs, feedforward loops, 3-cycles and circuit-specific motifs were counted with sparse
matrix algebra and compared with 200 networks from each of two null models: an Erdős–Rényi graph with the same
numbers of nodes and edges, and a degree-preserving rewiring within (presynaptic type, postsynaptic type) blocks
(Maslov & Sneppen, 2002), which asks whether a motif exceeds what cell types and degrees already explain (Milo et al.,
2002). A spatial motif tested whether the Dm3 cells converging on a TmY are arranged parallel or orthogonal to that TmY's
receptive-field axis (statistic: mean cos 2Δ, tested against uniform Δ).

**Structural receptive fields (RQ3).** Tm1 lattice coordinates (p, q) were converted to Cartesian space (OpticLobe.jl
convention; lattice axes h = 0°, q = 30°, p⊥ = 60°, v = 90°, q⊥ = 120°, p = 150°). For each Dm3 and TmY neuron, Tm1
inputs (≥ 2 synapses) were weighted by synapse count; the weighted covariance gives the principal axis
(orientation), the field size (σ) and the elongation. Orientation was also estimated from only the *k* strongest inputs
(k = 3, 5, 10). Within-type consistency (axial resultant length R) was tested against 1000 random 60° rotations of
each cell's field (preserving its shape and the lattice symmetry); compactness against shuffled Tm1 positions; per-cell
uncertainty with a Poisson bootstrap of synapse counts (100 resamples).

**Signed model (RQ4).** A rectified-linear model, r_Dm3 = ReLU(Σ s·w·r_Tm1) and r_TmY = ReLU(Σ s·w·r_Tm1 + Σ s·w·r_Dm3),
with w = fraction of the target's synaptic input and s = sign of the presynaptic neurotransmitter, was driven by dark
oriented bars (6 columns long, 12 orientations) centred on each TmY receptive field.
Three scenarios were compared: unsigned (all positive), glutamate inhibitory and glutamate excitatory (ACh excitatory and
GABA inhibitory in both). Selectivity is the orientation selectivity index (OSI, vector strength of doubled angles).

**Anatomy.** Neuron morphologies come from FlyWire skeletons; the brain outline is the FLYWIRE template mesh
(`flybrains`). The FlyWire volume is mirror-inverted, so the fly's right side appears on the left of images.


## 3. Results

### 3.1 RQ1 — A layered, one-way circuit

At ≥ 5 synapses the circuit graph has 4,649 nodes and 19,774 directed edges (density 9.2e-04). It is strongly asymmetric (index 0.93); only 8.2% of connections are reciprocated, 47% of synapses follow the Tm1 → Dm3 → TmY direction and 0.09% return to Tm1 (Fig. 2–3). These properties are stable across thresholds: the asymmetry index ranges from 0.81 to 0.97 between 1 and 10 synapses (Fig. 4).


![Figure 2](docs/figures/rq1_circuit_flow.png)

*Figure 2. Synaptic flow between classes. Arrow width ∝ √synapses; recurrent connections within a class are noted beside each node.*



![Figure 3](docs/figures/rq1_block_matrix.png)

*Figure 3. Fraction of each group's synaptic input (columns) coming from each presynaptic group (rows).*



![Figure 4](docs/figures/rq1_threshold_sensitivity.png)

*Figure 4. Topology metrics as a function of the synapse threshold (dashed line: threshold of the main graph).*


### 3.2 RQ2 — Motifs beyond chance

Against the Erdős–Rényi null, 7 of 7 motifs deviated from chance (|z| > 2), as expected for a network organised by cell type. The informative comparison is with the null that preserves types and degrees: over-represented motifs were Feedforward loop (A→B→C, A→C) (z = 464.8), FFL Tm1→Dm3→TmY + Tm1→TmY (z = 278.9), Reciprocal pair (A⇄B) (z = 194.4), TmY ⇄ TmY (z = 183.1), 3-cycle (A→B→C→A) (z = 117.4), Dm3 ⇄ Dm3 (z = 69.9), Dm3 ⇄ TmY (z = 19.3). (Fig. 5).

Spatially, the Dm3 cells converging on each TmY were **no pattern** to the TmY axis for TmY4 (mean cos 2Δ = 0.01, n = 150, p = 0.8); **parallel** to the TmY axis for TmY9q (mean cos 2Δ = 0.75, n = 126, p = 1.9e-32); **parallel** to the TmY axis for TmY9q⊥ (mean cos 2Δ = 0.70, n = 105, p = 4.9e-24) (Fig. 6).

Each TmY type draws its Dm3 input mainly from one subtype: TmY4 ← Dm3v (100%); TmY9q ← Dm3p (98%); TmY9q⊥ ← Dm3q (97%).


![Figure 5](docs/figures/rq2_motif_zscores.png)

*Figure 5. Motif z-scores against the two null models (red: above chance, blue: below, |z| > 2).*



![Figure 6](docs/figures/rq2_spatial_motif.png)

*Figure 6. Arrangement of converging Dm3 cells relative to each TmY's receptive-field axis (+1 parallel, −1 orthogonal; bars: 95% CI).*


### 3.3 The circuit in the brain

Real morphologies place the circuit in the optic lobe, with Dm3 arbors confined to the medulla and TmY neurons projecting onward (Fig. 7). A single TmY4 receives converging input from several Dm3 cells and from Tm1 cells directly, the feedforward loop of RQ2 made visible (Fig. 8); the same organisation is seen when the whole graph is drawn on the brain (Fig. 9).


![Figure 7](docs/figures/anat1_whole_brain.png)

*Figure 7. Sample Tm1, Dm3 and TmY neurons (real FlyWire skeletons) in the whole brain, frontal view.*



![Figure 8](docs/figures/anat3_TmY4_microcircuit.png)

*Figure 8. Microcircuit of one TmY4 (large node): morphologies of its strongest Dm3 and Tm1 inputs with synapses drawn as a graph (arrow width ∝ synapses).*



![Figure 9](docs/figures/anat4_graph_on_brain.png)

*Figure 9. The connection graph drawn on the anatomy: each node is a neuron's arbor centre; the strongest connections are shown, coloured by presynaptic type.*


### 3.4 RQ3 — Input geometry predicts orientation

The orientation axis estimated from Tm1 inputs matched the theoretical prediction for **6 of 6 key types** (Dm3p, Dm3q, Dm3v, TmY4, TmY9q, TmY9q⊥). Within-type consistency ranged from R = 0.81 to 0.94; every R exceeded the 60°-rotation null (p < 0.001), and receptive fields were more compact than with shuffled Tm1 positions (Table 1; Fig. 10–11). A few strong inputs suffice: with only the 5 strongest Tm1 inputs, 47%–90% of cells per type fall on the predicted axis (Fig. 12).


*Table 1. Structural receptive fields of the key cell types (orientation = axial mean).*

| type | cells | Tm1/cell | mean θ (°) | observed axis | predicted axis | cells on axis | R | p(R) |
|---|---|---|---|---|---|---|---|---|
| Dm3p | 484 | 5.00 | 143.3 | p | p | 83% | 0.92 | < 0.001 |
| Dm3q | 449 | 5.00 | 30.0 | q | q | 90% | 0.94 | < 0.001 |
| Dm3v | 320 | 6.00 | 85.5 | v | v | 77% | 0.92 | < 0.001 |
| TmY4 | 205 | 6.00 | 173.4 | h | h | 73% | 0.89 | < 0.001 |
| TmY9q | 172 | 9.00 | 43.1 | q | q | 52% | 0.81 | < 0.001 |
| TmY9q⊥ | 182 | 8.00 | 118.8 | q⊥ | q⊥ | 64% | 0.81 | < 0.001 |


![Figure 10](docs/figures/rq3_orientation_roses.png)

*Figure 10. Distribution of estimated orientations per cell type (dashed: axis predicted by Seung, 2024).*



![Figure 11](docs/figures/rq3_receptive_field_examples.png)

*Figure 11. Examples of structural receptive fields: Tm1 inputs (size ∝ synapses) and the 2σ ellipse.*



![Figure 12](docs/figures/rq3_topk_accuracy.png)

*Figure 12. Fraction of cells on the predicted axis using only the k strongest Tm1 inputs.*


### 3.5 RQ4 — Without synaptic sign, selectivity is undetermined

In the connectome-constrained model, the preferred orientation of the TmY types shifted by at most 2° across sign scenarios, whereas selectivity changed (Table 2; Fig. 13–14): making the Dm3 pathway inhibitory changed the median OSI by +0.08 to +0.24 relative to the unsigned network.


*Table 2. Median orientation selectivity index (OSI) of TmY types under each sign scenario.*

| median OSI | Unsigned | Glu inhibitory | Glu excitatory |
|---|---|---|---|
| TmY4 | 0.10 | 0.34 | 0.14 |
| TmY9q | 0.23 | 0.30 | 0.23 |
| TmY9q⊥ | 0.19 | 0.27 | 0.21 |


![Figure 13](docs/figures/rq4_tuning_curves.png)

*Figure 13. Mean normalised tuning curves of TmY types under three sign scenarios (dashed vertical line: predicted axis).*



![Figure 14](docs/figures/rq4_osi_by_scenario.png)

*Figure 14. Median orientation selectivity per TmY type and scenario.*


### 3.6 Single neurons

At the level of individual cells, the same pattern holds: each selected neuron's Tm1 inputs form an elongated field on the lattice (Fig. 15), and its local network combines Tm1 input with Dm3 → TmY convergence (Fig. 16).


![Figure 15](docs/figures/receptive_field_gallery.png)

*Figure 15. Structural receptive fields of the most connected neuron of each key type (colour = synapses per Tm1; dashed = predicted axis).*



![Figure 16](docs/figures/unified_network_panel.png)

*Figure 16. Local network and integrated analysis of the selected neurons: connectivity network, direct connections, synaptic volume, mean tuning, OSI per scenario and summary table.*


## 4. Discussion

**What structure reveals.** The Tm1 → Dm3 → TmY circuit is a layered, essentially one-way network. Its wiring goes beyond what cell-type identity and connection counts alone would produce: the feedforward loop in which Tm1 reaches TmY both directly and through Dm3 is over-represented. The geometry of Tm1 inputs predicts the orientation axis of downstream neurons in 6 of 6 types, consistent with Seung's (2024) predictions, and a handful of the strongest inputs is enough.

**What structure does not reveal.** Synapse counts fix *where* a neuron looks, but the same graph produces more or less selective neurons depending on whether glutamatergic Dm3 synapses excite or inhibit. Orientation *preference* is therefore a structural property, while orientation *selectivity* requires physiological information absent from the connectome — consistent with the view that connectomes constrain, but do not fully determine, circuit function (Lappalainen et al., 2024).

**Limitations.** Synapse count is only a proxy for synaptic strength; electrical synapses are invisible to
electron microscopy; neurotransmitter identity is predicted from images and its sign depends on the receptor; the model is
static (no temporal dynamics, adaptation or neuromodulation); and the data come from a single brain.

**Future work.** Compare the predicted orientation preferences with calcium-imaging recordings of Dm3 and TmY cells; add
temporal dynamics; and extend the analysis to other visual pathways.

## 5. Conclusion

From the connectome alone, the Tm1 → Dm3 → TmY circuit can be shown to be layered and directional, and enriched in a feedforward-loop motif. The spatial layout of each neuron's inputs predicts its preferred orientation. What the wiring diagram cannot provide is the sign of its synapses, and with it the strength of orientation selectivity.

## References

- Dorkenwald, S. et al. (2024). Neuronal wiring diagram of an adult brain. *Nature* 634, 124–138. https://doi.org/10.1038/s41586-024-07558-y
- Eckstein, N. et al. (2024). Neurotransmitter classification from electron microscopy images at synaptic sites in *Drosophila melanogaster*. *Cell* 187, 2574–2594. https://doi.org/10.1016/j.cell.2024.03.016
- Lappalainen, J. K. et al. (2024). Connectome-constrained networks predict neural activity across the fly visual system. *Nature* 634, 1132–1140. https://doi.org/10.1038/s41586-024-07939-3
- Maslov, S. & Sneppen, K. (2002). Specificity and stability in topology of protein networks. *Science* 296, 910–913. https://doi.org/10.1126/science.1065103
- Matsliah, A. et al. (2024). Neuronal parts list and wiring diagram for a visual system. *Nature* 634, 166–180. https://doi.org/10.1038/s41586-024-07981-1
- Milo, R. et al. (2002). Network motifs: simple building blocks of complex networks. *Science* 298, 824–827. https://doi.org/10.1126/science.298.5594.824
- Schlegel, P. et al. (2024). Whole-brain annotation and multi-connectome cell typing of *Drosophila*. *Nature* 634, 139–152. https://doi.org/10.1038/s41586-024-07686-5
- Seung, H. S. (2024). Predicting visual function by interpreting a neuronal wiring diagram. *Nature* 634, 113–123. https://doi.org/10.1038/s41586-024-07953-5
- OpticLobe.jl (H. S. Seung) — hexagonal-lattice conventions and data URLs: https://github.com/hsseung/OpticLobe.jl
- FlyWire Codex — https://codex.flywire.ai · Skeletons (Zenodo 10877326) — https://zenodo.org/records/10877326


---

# Supplementary material

## S1. How to reproduce this study

Everything below runs on a standard laptop. Times are approximate and depend on the connection speed.

### Step 1 — Get the code

```bash
git clone https://github.com/tiagosoutorocha-neuro/flywire-optic-lobe-tm1-dm3-tmy.git
cd flywire-optic-lobe-tm1-dm3-tmy
```

### Step 2 — Create the environment (Python 3.11+)

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1
```

Linux / macOS:

```bash
bash scripts/setup_env.sh python3.11
```

This creates `.venv/`, installs `requirements.txt` and this project's package (`src/ol_connectome`), and registers the
Jupyter kernel **"Python (ol-connectome)"**. Select that kernel in VS Code or JupyterLab.

### Step 3 — Get the data

Run `notebooks/00_setup_and_data.ipynb`. It downloads the public FlyWire files (~270 MB) into `data/` and caches the
circuit in `data/processed/`. For the anatomy figures (notebooks 05 and 06), also download the **5.4 GB** skeleton file
with a browser and save it in `data/`:

```
https://zenodo.org/records/10877326/files/sk_lod1_783_healed_ds2.parquet?download=1
```

Expected MD5: `a4c104776f33ec539ef859064c4de3df` (check with `Get-FileHash <file> -Algorithm MD5` on Windows or `md5sum <file>`).

### Step 4 — Run the analysis

Run the notebooks in order, or everything at once:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
```

| Notebook | Produces | Approx. time |
|---|---|---|
| `00_setup_and_data` | data download, cached circuit | 2–10 min (download) |
| `01_graph_and_matrix` | RQ1 · Figs. on flow, block matrix, thresholds | < 1 min |
| `02_network_motifs` | RQ2 · motif z-scores (200 × 2 null networks), spatial motif | 1–5 min |
| `03_structural_receptive_fields` | RQ3 · roses, examples, top-k, Table 1 | 1–3 min |
| `04_signed_model` | RQ4 · tuning curves, OSI, Table 2 | < 1 min |
| `05_neuroanatomy` | morphology and graph on the brain (needs skeletons) | 3–10 min |
| `06_single_neuron_profiles` | per-neuron profiles, local network, unified panel | 1–3 min |
| `07_presentation_panels` | 16:9 slide panels and `results/results_summary.md` | < 1 min |

### Step 5 — Rebuild this document

```powershell
.venv\Scripts\python.exe scripts\build_readme.py
```

This copies the figures to `docs/figures/` and rewrites `README.md` with the numbers from `results/tables/`.
`run_all.ps1` already runs it as its last step.

### Where each result comes from

| Result | File |
|---|---|
| RQ1 metrics and thresholds | `results/tables/rq1_threshold_sensitivity.csv` |
| Motif z-scores | `results/tables/rq2_motifs.csv` |
| Spatial motif | `results/tables/rq2_spatial_alignment.csv` |
| Table 1 | `results/tables/rq3_summary.csv` |
| Receptive field of every cell | `results/tables/rq3_receptive_fields_per_cell.csv` |
| Table 2 | `results/tables/rq4_scenarios.csv` |
| All figures (PNG 300 dpi + SVG) | `results/figures/` |

### Changing the analysis

All parameters (synapse thresholds, number of null networks and permutations, sign scenarios, bar size, colours) are in
`src/ol_connectome/config.py`. Change a value there and rerun the notebooks; the fixed random seed (`SEED = 42`) makes every random
step reproducible.

## S2. Repository structure

```
├── notebooks/            00–07, one stage per notebook
├── src/ol_connectome/    shared code: config, data, graph, receptive_fields, model, anatomy, plotting
├── scripts/              setup_env.ps1 / .sh, run_all.ps1, build_readme.py
├── docs/figures/         figures shown in this README (tracked by git)
├── data/                 raw and cached data (not tracked)
├── results/              all figures, tables and panels (not tracked)
├── requirements.txt
└── pyproject.toml
```

## S3. Software used for this version

Python 3.11.9 on Windows.

| Package | Version |
|---|---|
| numpy | 2.4.6 |
| pandas | 3.1.2 |
| scipy | 1.17.1 |
| matplotlib | 3.11.2 |
| networkx | 3.6.1 |
| pyarrow | 26.0.1 |
| navis | 1.12.0 |
| flybrains | 0.6.3 |

## S4. Troubleshooting

| Problem | Fix |
|---|---|
| `ExecutionPolicy` error when activating `.venv` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| A download fails (HTTP 403/404) | download the file with a browser from the link printed by notebook 00 and put it in `data/` |
| Notebook 05 says the skeleton file is missing | see Step 3; the file must be in `data/` with its original name |
| Kernel "Python (ol-connectome)" not listed | rerun `scripts/setup_env.ps1`, then reload VS Code |

## License

Code: MIT (see `LICENSE`). FlyWire data are subject to their own terms; please cite the original data papers.
