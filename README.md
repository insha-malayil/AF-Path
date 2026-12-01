# AF-Path

AF-Path generates and refines transition pathways for protein conformational
changes, starting from AlphaFold2 predictions. The pipeline has four stages.
(1) **Sampling enrichment** builds an AlphaFold2/ColabFold ensemble by repeated
MSA subsampling. Each round is enriched toward each of the two end-state
structures by Cα-RMSD. (2) **Node preparation** selects an ordered set of
intermediate structures (nodes) between the two end states from this ensemble in
collective-variable (CV) space. Each node is then re-predicted with ColabFold
from its purified MSA (per-node MSA purification), and gaps between nodes are
filled by sequence-space interpolation. (3) The
**string method with swarms of trajectories (SMwST)** refines the node path in
NAMD with Colvars, and the converged string is smoothed. (4) **Umbrella sampling**
runs along images interpolated through the converged string, and MBAR turns the
windows into a free-energy profile along the path.

The worked example is the open-to-closed transition of *E. coli* adenylate
kinase (AdK); see [examples/adk/README.md](examples/adk/README.md).

## Pipeline

| Stage | Scripts | What it does |
|---|---|---|
| 1. Sampling enrichment | `scripts/Sampling_Enrichment/` | Runs rounds of MSA subsampling and ColabFold prediction, keeps the predictions closest to each target end state (Cα-RMSD) and repeats until the enrichment converges. Writes `final/all_metrics_with_ref.csv`, which node selection reads. |
| 2. Node preparation | `scripts/Node_Preparation/` | Node selection in four phases: (1) directed node selection from endpoint A to endpoint B in CV space, scored in Cα space; (2) per-node MSA purification and per-node ColabFold; (3) sequence-space interpolation to fill CV-space gaps; (4) final node replacement: each intermediate is replaced by the closest purified or interpolated prediction. Writes `selected_nodes/`. |
| 3. SMwST | `scripts/SMwST/` | Prep chain `prep/00_*` to `prep/05_*`: stage the nodes, build, solvate and ionize them (VMD), minimize, equilibrate and run a CV-restrained equilibration (NAMD). Then `smwst_coordinator.py` runs the string iterations: swarms per image, string update, smoothing and reparametrization. `string_convergence.py` analyzes convergence and `extract_principal_curve.py` computes the smoothed converged string. |
| 4. Umbrella sampling | `scripts/Umbrella_Sampling/` | Writes the converged node Cα back into the node files, fits a Cartesian Cα cubic spline through the nodes to get the window images, equilibrates one start state per image, then runs production windows, each with a harmonic bias on the Cα RMSD to its own image. `analyze/run_mbar.py` computes the PMF with pymbar; `analyze/pmf_convergence.py` runs forward and reverse block-MBAR checks. |

The node-selection phases in the paper map to these modules in `src/af_path/nodes/`.
`selection_pipeline.py` runs them in order, driven by `scripts/Node_Preparation/run_node_selection.py`.

| Paper term | Module |
|---|---|
| Directed node selection | `selection_algorithm.py` |
| Per-node MSA purification | `node_voting.py`, `post_voting.py` |
| Sequence-space interpolation | `gap_analysis.py`, `hybrid_msa.py` |
| Final node replacement | `node_replacement.py` |

The CVs can be of three types, set by `cv.type` in the path config:
`geometric` (angles, distances or dihedrals between atom groups),
`pca_cartesian` (principal components of superposed Cα coordinates) or `rmsd`
(Cα-RMSD to each end state). All CVs in one path must be of the same type.

## Repository layout

```
AF-Path/
├── configs/
│   ├── site.example.sh       site settings template (SLURM, binaries)
│   └── templates/            path and sampling config templates for a new protein
├── examples/
│   └── adk/                  adenylate kinase example: configs/, inputs/, scripts/
├── scripts/
│   ├── Sampling_Enrichment/  stage 1
│   ├── Node_Preparation/     stage 2
│   ├── SMwST/                stage 3 (prep/, namd/, slurm/, coordinator, analysis)
│   └── Umbrella_Sampling/    stage 4 (prep/, namd/, slurm/, analyze/)
├── src/
│   └── af_path/              Python package: sampling, nodes, smwst, umbrella, utils
├── tests/                    pytest suite: nodes, sampling, smwst, umbrella, utils
├── logs/
│   └── slurm/                SLURM logs of the static job scripts
├── reference/
│   └── toppar/               CHARMM36m force-field files (written by fetch_charmm_toppar.py)
├── CITATION.cff
├── environment.yml
├── LICENSE
├── pyproject.toml
├── README.md
└── THIRD_PARTY_NOTICES   license of the code adapted from AF-ClaSeq
```

Runs create `results/` (all pipeline outputs) and `logs/` (SLURM and stage
logs) in the repository root. Both are git-ignored.
`scripts/SMwST/prep/fetch_charmm_toppar.py` writes the force-field files to
`reference/toppar/` by default.

## Requirements

**Python** 3.10 or later, with the packages listed in `environment.yml`:
numpy, scipy, pandas, matplotlib, MDAnalysis, biopython, scikit-learn, joblib,
pymbar (version 4), tqdm and pyyaml. Tested versions:

| Package | Version |
|---|---|
| Python | 3.11.13 |
| numpy | 1.26.4 |
| scipy | 1.16.1 |
| pandas | 1.5.3 |
| matplotlib | 3.10.5 |
| MDAnalysis | 2.8.0 |
| biopython | 1.85 |
| scikit-learn | 1.7.1 |
| joblib | 1.5.1 |
| pymbar | 4.0.3 |
| tqdm | 4.66.5 |
| pyyaml | 6.0.2 |

**External programs** (install separately):

- NAMD 3.0.2, GPU build, with Colvars. The NAMD inputs use `CUDASOAintegrate on`.
- VMD 1.9.3, with psfgen, solvate and autoionize, for system building.
- ColabFold 1.5.5 (localcolabfold) in its own environment. Jobs call
  `colabfold_batch` and the ColabFold environment's own `python`.
- SLURM. All GPU stages are submitted as SLURM jobs.

**Force field.** The CHARMM36m topology and parameter files are not
redistributed. Fetch them once from the repository root:

```bash
python scripts/SMwST/prep/fetch_charmm_toppar.py
```

The script downloads the official toppar archives from the MacKerell lab
(<https://mackerell.umaryland.edu/charmm_ff.shtml>). It extracts only the six
files the pipeline reads (`top_all36_prot.rtf`, `par_all36m_prot.prm`,
`par_all36_na.prm`, `toppar_all36_na_nad_ppi.str`, `top_all36_na.rtf` and a
NAMD-compatible `toppar_water_ions_namd_compatible.str`) and checks each one
against `scripts/SMwST/prep/charmm_toppar.sha256`. It writes the files to
`reference/toppar/`, where `01_run_build_all.sh` and `00_create_refs.py` look
for them. Options: `--dest <dir>`, `--tarball-dir <dir>` (use archives you
have already downloaded), `--keep-tarballs <dir>` and `--force`.

## Installation

```bash
git clone https://github.com/insha-malayil/AF-Path
cd AF-Path
conda env create -f environment.yml    # also installs af_path in editable mode
conda activate af_path
pytest
```

To use an existing Python 3.10 or later environment instead, run
`pip install -e .` from the repository root.

Run all scripts from the repository root; the static job scripts check that
they were submitted from a directory that contains `pyproject.toml`. After a
non-editable install, set `AFPATH_ROOT` to the clone or run from inside it.

## Site configuration

Site settings come from environment variables, documented in
`configs/site.example.sh`. Copy that file **outside** the repository (for
example to `~/.config/af_path/site.env`), fill it in and source it from your
shell start-up file so that sbatch, the job scripts, the node-selection driver and the SMwST
coordinator all see it. Every variable is optional.

| Variable | Used for | When unset |
|---|---|---|
| `SBATCH_ACCOUNT` | SLURM account (standard sbatch variable). A non-null `slurm.account` in a config overrides it. | sbatch default |
| `AFPATH_GPU_CLUSTER`, `AFPATH_GPU_PARTITION` | SMwST node jobs, ColabFold child jobs, umbrella-sampling and image-equilibration arrays | flag omitted |
| `AFPATH_CPU_CLUSTER`, `AFPATH_CPU_PARTITION` | SMwST coordinator job | flag omitted |
| `AFPATH_NAMD` | NAMD binary | `namd3` |
| `AFPATH_VMD` | VMD binary | `vmd` |
| `AFPATH_PYTHON` | Python with the af_path dependencies | `python3` |
| `AFPATH_SITE_SETUP` | File sourced by job scripts as `source "$AFPATH_SITE_SETUP" <role>`, with role `namd`, `analysis` or `colabfold`. The file must be POSIX-sh compatible. | nothing sourced |

For jobs that AF-Path code submits itself, a non-null config value
(`slurm.coordinator.*`, `slurm.node_job.*`, `slurm.account`) takes precedence
over the environment variable. Static job scripts that you submit with `sbatch`
set no account, cluster or partition. Pass `-A`, `-M` or `-p` on the sbatch
command line when the defaults are not what you want. ColabFold jobs do not use
`AFPATH_PYTHON`. They use the ColabFold environment, which the site hook
activates for role `colabfold`. Static job scripts write SLURM logs to
`logs/slurm/`.

`configs/site.example.sh` lists every variable, its fallback and an example
`site_setup.sh`.

## Usage

Each stage is driven by YAML configs: one `sampling_config.yaml` per system,
and one path config per path. The path config drives node selection, SMwST
preparation and production, and umbrella sampling. `<PATH_ROOT>` is the
results folder of one path, `results/<protein>/<variant>/<path_name>`.

**1. Sampling enrichment**

```bash
sbatch scripts/Sampling_Enrichment/slurm/run_enrichment.sh configs/<protein>/<variant>/sampling_config.yaml
```

`prediction.cuda_devices` in the config must list as many GPU ids as
`--gpus-per-node` in the job script.

**2. Node selection**

```bash
sbatch scripts/Node_Preparation/slurm/run_node_selection.sh configs/<protein>/<variant>/<path>.yaml
```

This job runs `run_node_selection.py`, which submits one ColabFold child job
(`slurm/per_node_colabfold.sh`) per prediction directory. The driver job requests
no GPU; each child job requests one GPU (partition from `AFPATH_GPU_PARTITION`).
Where the default partition has only GPU nodes, submit the driver with
`--gpus-per-node=1` or `-p <cpu partition>`.

**3. SMwST preparation and production**

| Script | Purpose |
|---|---|
| `scripts/SMwST/prep/00_stage_nodes.py` | Copy the selected nodes into the SMwST input folder (apo route). |
| `scripts/SMwST/prep/01_run_build_all.sh` | Build, solvate and ionize every node (VMD). |
| `scripts/SMwST/prep/00_create_refs.py` | Write the reference PDB files the Colvars configs use. |
| `scripts/SMwST/prep/02_generate_colvars.py` | Write the per-node Colvars configs. |
| `scripts/SMwST/prep/03_submit_minimize.sh` | Minimize every node (SLURM array). |
| `scripts/SMwST/prep/_gate_validate.sh` | Check every node's output and submit the next stage. |
| `scripts/SMwST/prep/04_submit_equilibrate.sh` | Equilibrate every node (submitted by the gate). |
| `scripts/SMwST/prep/05_submit_cv_equil.sh` | Run the CV-restrained equilibration (submitted by the gate). |
| `scripts/SMwST/slurm/submit_coordinator.sh` | Submit the SMwST coordinator, which runs the string iterations. |

`_gate_validate.sh` checks every node and submits the next stage. Start the
coordinator only after the last gate has passed. Ligand-bound systems use
`prep/propagation_prep.py` via `prep/submit_propagation.sh`.

**4. Convergence, smoothed converged string and umbrella sampling**

| Script | Purpose |
|---|---|
| `scripts/SMwST/string_convergence.py` | Measure how much the string still moves, per node and for the whole string. |
| `scripts/SMwST/convergence_onset.py` | Find the convergence onset of the string from its per-iteration Cα coordinates. |
| `scripts/SMwST/extract_principal_curve.py` | Average the strings of the converged window and fit the smoothed converged string. |
| `scripts/Umbrella_Sampling/prep/stage_us_nodes.py` | Create the US node folder from the prepared SMwST nodes. |
| `scripts/Umbrella_Sampling/prep/refresh_nodes_from_converged.py` | Replace the node Cα positions with the converged-window average. |
| `scripts/Umbrella_Sampling/prep/spline_images.py` | Interpolate the converged nodes to the US images. |
| `scripts/Umbrella_Sampling/prep/equil_images.py` | Build and equilibrate a starting state for every image. |
| `scripts/Umbrella_Sampling/prep/setup_us.py` | Set up and submit the US production windows. |
| `scripts/Umbrella_Sampling/slurm/run_mbar_case.sbatch` | Compute the PMF with MBAR. |
| `scripts/Umbrella_Sampling/analyze/pmf_block_bootstrap.py` | Compute the PMF along the path with a moving-block bootstrap error band. |
| `scripts/Umbrella_Sampling/slurm/pmf_convergence_case.sbatch` | Run the forward and reverse block-MBAR convergence check. |

`equil_images.py` and `setup_us.py` submit their arrays and a validation job;
run `setup_us.py` only after that validation has passed.

The full commands with every argument are in
[examples/adk/README.md](examples/adk/README.md), and each script's `--help`
lists its options.

### A new protein

`configs/templates/` contains one path config template per CV type
(`path_geometric.yaml`, `path_pca.yaml`, `path_rmsd.yaml`) and a
`sampling_config.yaml` template. Copy them to
`configs/<protein>/<variant>/` and fill them in:

- replace every `"<placeholder>"` string;
- set every value marked `REQUIRED`;
- review every value marked `CHOICE`. These are working values from the AdK
  example; they run as they are, but may not suit your system.

Unmarked numbers are method parameters set to the apo AdK example values.

## Tests

```bash
pytest
```

The tests run without NAMD, VMD, ColabFold or a SLURM installation. Where a
test exercises job submission, it uses a stand-in `sbatch`.

## Relation to AF-ClaSeq

- The M-fold shallow-MSA sampling (`src/af_path/sampling/`) implements the sampling procedure of AF-ClaSeq.
- The per-node MSA purification (`scripts/Node_Preparation/`) is an independent implementation of the AF-ClaSeq sequence-voting scheme.
- Some utility code is adapted from AF-ClaSeq. See [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
- Reference: Xing et al., *Nat. Commun.* **2026**, DOI [10.1038/s41467-026-79677-1](https://doi.org/10.1038/s41467-026-79677-1).

## Citation

If you use AF-Path, please cite:

> Malayil, I.; Xing, E.; Cheng, X. Manuscript in preparation.

Citation metadata is in `CITATION.cff`. Please also cite the software and
methods the pipeline relies on:

- **AlphaFold2**: Jumper, J. et al. *Nature* **2021**, 596, 583–589.
- **ColabFold**: Mirdita, M.; Schütze, K.; Moriwaki, Y.; Heo, L.; Ovchinnikov, S.; Steinegger, M. *Nat. Methods* **2022**, 19, 679–682.
- **String method with swarms of trajectories**: Pan, A. C.; Sezer, D.; Roux, B. *J. Phys. Chem. B* **2008**, 112, 3432–3440.
- **NAMD**: Phillips, J. C. et al. *J. Chem. Phys.* **2020**, 153, 044130.
- **Colvars**: Fiorin, G.; Klein, M. L.; Hénin, J. *Mol. Phys.* **2013**, 111, 3345–3362.
- **VMD**: Humphrey, W.; Dalke, A.; Schulten, K. *J. Mol. Graphics* **1996**, 14, 33–38.
- **CHARMM36m**: Huang, J. et al. *Nat. Methods* **2017**, 14, 71–73.
- **MDAnalysis**: Michaud-Agrawal, N.; Denning, E. J.; Woolf, T. B.; Beckstein, O. *J. Comput. Chem.* **2011**, 32, 2319–2327; Gowers, R. J. et al. *Proc. 15th Python in Science Conf.* **2016**, 98–105.
- **MBAR / pymbar**: Shirts, M. R.; Chodera, J. D. *J. Chem. Phys.* **2008**, 129, 124105.

## License

MIT. See [LICENSE](LICENSE). Code adapted from AF-ClaSeq keeps its MIT notice in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
