# Example: adenylate kinase (open to closed)

This example runs AF-Path on the open-to-closed transition of *E. coli*
adenylate kinase (AdK, 214 residues). The open state is PDB 4AKE (endpoint A)
and the closed state is PDB 1AKE (endpoint B). The example has five path
configs:

| Config | System | CVs (`cv.type`) | `<PATH_ROOT>` |
|---|---|---|---|
| `configs/apo/path_a.yaml` | apo | `theta_NMP`, `theta_LID` hinge angles (`geometric`) | `results/adk/apo/Path_A` |
| `configs/apo/path_b.yaml` | apo | `PC1`, `PC2` of Kabsch-aligned Cα coordinates (`pca_cartesian`) | `results/adk/apo/Path_B` |
| `configs/apo/path_c.yaml` | apo | `rmsd_open`, `rmsd_closed` Cα-RMSD to 4AKE and 1AKE (`rmsd`) | `results/adk/apo/Path_C` |
| `configs/apo/path_0.yaml` | apo, linear-morph control | `theta_NMP`, `theta_LID` (`geometric`) | `results/adk/apo/Path_0` |
| `configs/holo/path_a.yaml` | holo, AP5A-bound | `theta_NMP`, `theta_LID` (`geometric`) | `results/adk/holo/Path_A` |

Path 0 starts from a straight Cartesian morph between the two crystal structures
instead of selected nodes; how it is built is described in `scripts/path0/README.md`.

The sampling-enrichment config is `configs/apo/sampling_config.yaml`. The apo path
configs select 23 intermediate nodes, giving a string of 25 images
(`smwst.num_images: 25`); holo Path A uses the apo Path A nodes with the ligand
grafted on. There is one enrichment pool for both systems: AlphaFold2 predicts the
protein without its ligand, so the apo pool is also the holo pool.

The example is computationally expensive. The ColabFold stages and all MD
stages need GPU nodes under SLURM.

## Inputs

`examples/adk/inputs/`:

| File | Content |
|---|---|
| `apo/open_4ake.pdb` | Open end state (4AKE), protein only, chain A, residues 1–214. Used as `system.ref_open` and as an enrichment target. |
| `apo/closed_1ake.pdb` | Closed end state (1AKE), protein only. Used as `system.ref_closed` and as an enrichment target. |
| `apo/filtered_sequences_source_KAD.a3m` | Source MSA for AdK; the first sequence is the query. |
| `holo/open_holo.pdb`, `holo/closed_holo.pdb` | Open and closed end states with AP5A (residue name `AP5`). |
| `holo/filtered_sequences_holo.a3m` | MSA for the holo configs. Identical to the apo MSA. |
| `holo/ap5a_charged.str` | CHARMM topology and parameter stream for AP5A (`RESI AP5`, charge −5). It needs `top_all36_na.rtf`, `par_all36_na.prm` and `toppar_all36_na_nad_ppi.str`, which `fetch_charmm_toppar.py` provides. |
| `cv_definitions/q1_config.json` | `theta_NMP` (`q1_angle`): NMP–CORE hinge angle, defined by three residue groups. |
| `cv_definitions/q2_config.json` | `theta_LID` (`q2_angle`): LID–CORE hinge angle. |
| `cv_definitions/geometric_config.json` | Both hinge angles, computed for every predicted structure in sampling enrichment and node selection, plus `dLN_distance` (metrics tables only, not a CV). |
| `cv_definitions/rmsd_open_config.json`, `rmsd_closed_config.json` | Cα-RMSD to 4AKE and to 1AKE (Path C SMwST CVs). |
| `cv_definitions/rmsd_config.json` | Both RMSD CVs (Path C node selection). |
| `cv_definitions/voting_rmsd_config.json` | RMSD over NMP and LID after superposition on CORE, used for per-node MSA purification in node selection. |
| `cv_definitions/core_domain_residues.json` | CORE, NMP and LID residue ranges. Used as `--core-json` for the Cartesian check in `string_convergence.py`. |

## Before you start

From the repository root, after installation (see the top-level README) and
after sourcing your site settings (`configs/site.example.sh`):

```bash
mkdir -p logs/slurm
python scripts/SMwST/prep/fetch_charmm_toppar.py      # CHARMM36m files -> reference/toppar/
```

`prep.his_patch_resids: [126, 134, 172]` in the example configs sets the
histidines that are patched as HSE. All other histidines are built as HSD.

## Apo Path A, step by step

All commands are run from the repository root. Set:

```bash
CFG=examples/adk/configs/apo/path_a.yaml
ROOT=results/adk/apo/Path_A
NAME=Path_A
```

### 1. Sampling enrichment

```bash
sbatch scripts/Sampling_Enrichment/slurm/run_enrichment.sh examples/adk/configs/apo/sampling_config.yaml
```

This job runs `01_run_enrichment.py` over all GPUs in the allocation. Its
header requests `--nodes=10 --gpus-per-node=2`; `prediction.cuda_devices: "0,1"`
must match the GPUs per node. The outputs, written under
`results/adk/apo/Sampling_Enrichment/`, are per-round folders plus
`final/all_metrics.csv` and `final/all_metrics_with_ref.csv`. Node selection
reads the second of these. All three apo paths share this pool.

### 2. Node selection

```bash
sbatch scripts/Node_Preparation/slurm/run_node_selection.sh $CFG
```

The node-selection driver runs phases 1 to 4 and submits one ColabFold child job per
prediction directory (`slurm/per_node_colabfold.sh`). It writes to
`$ROOT/Node_Selection/`:

- `initial_nodes/`
- `msa_purification/`
- `hybrid_msa_enrichment/`
- `selected_nodes/`, holding `nodes.csv` and `structures/` with
  `endpoint_A_start.pdb`, `node_01.pdb` to `node_23.pdb` and `endpoint_B_end.pdb`.

Logs go to `logs/apo/path_a/node_selection/`.

### 3. SMwST preparation

```bash
python scripts/SMwST/prep/00_stage_nodes.py $ROOT $CFG
sbatch scripts/SMwST/prep/01_run_build_all.sh $ROOT $CFG
```

`00_stage_nodes.py` copies `selected_nodes/structures/` to
`$ROOT/SMwST/inputs/structures/node_00.pdb ... node_24.pdb`. It never
overwrites existing files unless you pass `--force`; `--dry-run` prints the
mapping only. `01_run_build_all.sh` does the following:

1. copies the toppar files into `$ROOT/SMwST/inputs/toppar/`;
2. determines one bounding box for all nodes;
3. builds, solvates and ionizes every node with VMD, writing `node_NN_ion.psf`,
   `node_NN_ion.pdb`, `_cell.dat` and `_constraints.pdb` to
   `$ROOT/SMwST/inputs/nodes/`.

Its logs go to `$ROOT/SMwST/logs/prep/`. When the build job has finished:

```bash
python scripts/SMwST/prep/00_create_refs.py $ROOT $CFG
python scripts/SMwST/prep/02_generate_colvars.py $ROOT $CFG
```

`00_create_refs.py` writes `$ROOT/SMwST/inputs/refs/ref_open_ca.pdb` and
`ref_closed_ca.pdb`. Path A needs them because `smwst.anchor_endpoints.enabled`
is true. `02_generate_colvars.py` writes the following:

- `$ROOT/SMwST/inputs/nodes/node_NN_colvars.conf`
- `$ROOT/SMwST/inputs/initial_string_25_nodes.csv`

Minimization, equilibration and CV-restrained equilibration run as 25-task job
arrays chained by gate jobs:

```bash
jid=$(sbatch --parsable --array=0-24 --time=01:00:00 \
    scripts/SMwST/prep/03_submit_minimize.sh $ROOT $CFG)        # time = prep.slurm.time_minimize
sbatch --dependency=afterany:${jid%%;*} scripts/SMwST/prep/_gate_validate.sh \
    $ROOT $CFG min 04_submit_equilibrate.sh
```

Each gate checks every node. It requires `node_NN_<stage>.coor`, `.vel` and
`.xsc`, an `End of program` line in the NAMD log and no `FATAL ERROR` line.
If all nodes pass, the gate submits the next stage with the wall time from
`prep.slurm.time_equilibrate` or `time_cv_equil`, plus a follow-on gate. If any
node fails, it stops the chain. Gate reports are written to
`$ROOT/SMwST/logs/prep/gate_min.log`, `gate_eq.log` and `gate_cveq.log`. The
chain is complete when `gate_cveq.log` reports that all nodes pass. The final
prep outputs are `$ROOT/SMwST/inputs/nodes/node_NN_cveq.{coor,vel,xsc}`.

### 4. SMwST production

```bash
bash scripts/SMwST/slurm/submit_coordinator.sh $ROOT $CFG
```

This submits the coordinator as a CPU job. The coordinator in turn submits one
GPU job per image per iteration (`slurm/run_node.sh`, which runs swarms and
then the restrained equilibration). The number of iterations comes from
`smwst.max_iter`; an optional third argument overrides it. The example ran 120
iterations for Path A, 140 for Path B, 110 for Path C, 150 for Path 0 and 120
for holo Path A. Outputs:

- `$ROOT/SMwST/results/smwst/`: `iter_NNN/string_NNN.csv`, `convergence.csv`
  and `checkpoint.json`. A resubmitted coordinator resumes from the checkpoint.
- `$ROOT/SMwST/logs/smwst/coordinator_<jobid>.out`: the coordinator log.

### 5. Convergence and the smoothed converged string

```bash
python scripts/SMwST/string_convergence.py --roots $ROOT --out-dir $ROOT/SMwST/convergence \
    --cartesian $ROOT --core-json examples/adk/inputs/cv_definitions/core_domain_residues.json
python scripts/SMwST/convergence_onset.py --roots $ROOT
python scripts/SMwST/extract_principal_curve.py --path-root $ROOT --config $CFG --conv-iter <C> --last-iter <L>
```

`string_convergence.py` measures, per node and for the whole string, how much the
string still moves in CV space from iteration to iteration, and writes
`string_convergence_apo_Path_A.yaml`, `node_cv_status_apo_Path_A.csv`,
`cross_path_table.yaml` and figures to `--out-dir` (`--cartesian $ROOT` adds the
Cartesian CORE-Cα check and builds the Cα cache of the strings).
`convergence_onset.py` reports the iteration from which the block-averaged
Cartesian Cα string stops drifting away from its starting position; it reads
that Cα cache.

`extract_principal_curve.py` writes `converged_avg_string.csv`,
`principal_curve_200pts.csv`, `spline_params.json` and plots to
`$ROOT/Free_Energy/Principal_Curve/results/`. It averages the strings of
iterations `<C>` to `<L>` (both inclusive), the first and last iterations of the
converged window you choose; pass the same `<C>` and `<L>` to
`refresh_nodes_from_converged.py` in step 6.

### 6. Umbrella sampling

First make the umbrella-sampling node folder. For the apo paths use `--link`, which
makes it a symlink to the SMwST node folder, so that `equil_images.py`, which reads
`SMwST/inputs/nodes` when it picks each window's starting node, also sees the
refreshed node coordinates; for holo Path A use a copy (the default):

```bash
python scripts/Umbrella_Sampling/prep/stage_us_nodes.py $ROOT $CFG --link    # apo paths
python scripts/Umbrella_Sampling/prep/stage_us_nodes.py $ROOT $CFG           # holo Path A
```

With `--link`, `refresh_nodes_from_converged.py` (below) edits
`SMwST/inputs/nodes/node_NN_ion.pdb` in place (a `.seed_backup` copy is kept).

Then run the following, with `<C>` and `<L>` the first and last iterations of the
converged window you choose from step 5:

```bash
python scripts/Umbrella_Sampling/prep/refresh_nodes_from_converged.py --path-root $ROOT --config $CFG \
    --conv-iter <C> --last-iter <L> \
    --ref-open examples/adk/inputs/apo/open_4ake.pdb --ref-closed examples/adk/inputs/apo/closed_1ake.pdb
python scripts/Umbrella_Sampling/prep/spline_images.py --path-root $ROOT --config $CFG --n-images 75 --case-name run1
python scripts/Umbrella_Sampling/prep/equil_images.py --path-root $ROOT --config $CFG --case-name run1
```

- `refresh_nodes_from_converged.py` replaces the Cα positions in
  `Free_Energy/Umbrella_Sampling/inputs/nodes/node_NN_ion.pdb` with the
  post-convergence average. It keeps a one-time `node_NN_ion.seed_backup.pdb`
  and writes diagnostics to `refresh_diagnostics/`. Run it with `--dry-run`
  first to preview the change; `--restore` (with the same `--path-root` and
  `--config`) undoes it. This script and `spline_images.py` read the node count
  from `smwst.num_images` and the residue count from `system.n_residues`, and
  select the Cα atoms of residues 1 to `n_residues`.
- `spline_images.py` writes the window images to
  `Free_Energy/Umbrella_Sampling/run1/inputs/images_spline/`. `--n-images` must
  equal `umbrella_sampling.cases.run1.n_images` in the config (75 for apo Paths
  A/B/C; 100 for Path 0 and holo Path A).
- `equil_images.py` writes the start states to
  `Free_Energy/Umbrella_Sampling/run1/inputs/images_equilibrated/` and submits
  the equilibration array and a dependent validation job. The validation job
  runs `analyze/validate_equil.py` and writes `per_image.csv`,
  `inter_image_spacing.csv` and `summary.txt` to `images_equilibrated/validation/`.
  The default thresholds depend on the system. To re-check with other limits,
  run `validate_equil.py` by hand with `--rmsd-spline-max`,
  `--inter-image-mean-max` and `--inter-image-max`.

When validation passes, submit production:

```bash
python scripts/Umbrella_Sampling/prep/setup_us.py --path-root $ROOT --config $CFG --case-name run1
```

This writes `Free_Energy/Umbrella_Sampling/run1/us_production/` and submits the
window array and a dependent validation job. The paper's PMFs were computed
from 10 ns of sampling per window for apo Paths A-C, 15 ns for Path 0 and 20 ns
for holo Path A, keeping the last 5 ns (5-10, 10-15 and 15-20 ns). Each window runs in one job; the case's
`walltime` (24 h here) sets its time limit. Windows that stopped early can be
resumed with `--restart
--image-index <i,j,k> [--target-ns <ns>]`. The restart's validation job merges
the continuation into the main trajectory with `analyze/merge_us_parts.py`.

### 7. MBAR free-energy profile

```bash
CASE_DIR=$PWD/$ROOT/Free_Energy/Umbrella_Sampling/run1
mkdir -p $CASE_DIR/analysis/convergence
sbatch --job-name=mbar_${NAME}_run1 --output=$CASE_DIR/analysis/mbar_slurm_%j.out \
    scripts/Umbrella_Sampling/slurm/run_mbar_case.sbatch $ROOT run1 $CFG
sbatch --job-name=pmf_conv_${NAME}_run1 --output=$CASE_DIR/analysis/convergence/pmf_conv_slurm_%j.out \
    scripts/Umbrella_Sampling/slurm/pmf_convergence_case.sbatch $ROOT run1 $CFG
```

`run_mbar_case.sbatch` runs `analyze/run_mbar.py --subsample`. It writes
`pmf.csv`, `pmf.png` and `mbar_results.yaml` to `run1/analysis/`.
`pmf_convergence_case.sbatch` runs the forward and reverse block-MBAR
diagnostic and writes to `run1/analysis/convergence/`. Both jobs take the run
folder, the case name and the path config.

`run_mbar.py` gives the PMF with MBAR analytic errors.
`scripts/Umbrella_Sampling/analyze/pmf_block_bootstrap.py` gives the moving-block
bootstrap uncertainties reported in the paper. For apo Path A (run it as a SLURM CPU
job; `--workers` defaults to `$SLURM_CPUS_PER_TASK`):

```bash
python scripts/Umbrella_Sampling/analyze/pmf_block_bootstrap.py --path-root $ROOT --config $CFG \
    --case-name run1 --block-length 125 --n-boot 300 --seed 20260710 \
    --ref-string-root $ROOT --ref-first-iter <R1> --ref-last-iter <R2>
```

`--ref-string-root`, `--ref-first-iter` and `--ref-last-iter` (inclusive) set the
converged-string reference for the statistical inefficiency that the block length must
exceed; the paper used the 30 iterations after each path's convergence onset
(`convergence_onset.py`, step 5). For apo Paths B and C, Path 0 and holo Path A the
paper used `--block-length` 100, 100, 125 and 150 frames with `--n-boot` 300, 300, 120
and 120 (same seed); holo Path A also takes `--ref-core-json
examples/adk/inputs/cv_definitions/core_domain_residues.json`.

### Paths B and C

Set `CFG`, `ROOT` and `NAME` for the path, then repeat steps 2 to 7:

```bash
CFG=examples/adk/configs/apo/path_b.yaml; ROOT=results/adk/apo/Path_B; NAME=Path_B   # Path B
CFG=examples/adk/configs/apo/path_c.yaml; ROOT=results/adk/apo/Path_C; NAME=Path_C   # Path C
```

Step 1 is shared. Path B fits its PCA during node selection; the fitted model
is in `Node_Selection/pca_cache/pca_model.npz`, and the later stages read it
from there. Both configs set `node_selection.cv_normalisation: none`, so the CV
distances of sequence-space interpolation and final node replacement are in native
CV units. Path A uses the default, `range`, which divides each CV by its range over
the pool. In step 5, Path C's two
RMSD-to-endpoint CVs are nearly collinear, so its convergence iteration comes
from the Cartesian check: pass `--degenerate-cv $ROOT` (with `--cartesian
$ROOT`) to `string_convergence.py`.

## Holo Path A (AP5A-bound)

The holo config (`examples/adk/configs/holo/path_a.yaml`, `<PATH_ROOT>`
`results/adk/holo/Path_A`) differs from apo Path A in these ways.

- **Nodes**: holo Path A does not run its own node selection. It uses the apo
  Path A nodes and grafts the crystal AP5A from `ligand.source_pdb`
  (`examples/adk/inputs/holo/closed_holo.pdb`) onto each of them after
  superposition on `ligand.grafting.superimpose_selection`. Run apo Path A
  node selection first, then:

  ```bash
  python scripts/SMwST/prep/00_stage_nodes.py --graft-ligand results/adk/holo/Path_A \
      examples/adk/configs/holo/path_a.yaml \
      --selected-dir results/adk/apo/Path_A/Node_Selection/selected_nodes
  ```

  This copies the apo selected nodes to `results/adk/holo/Path_A/Node_Selection/selected_nodes/`
  and writes the grafted `SMwST/inputs/structures/node_NN.pdb`. With
  `prep.align_nodes: true`, `01_run_build_all.sh` then aligns all grafted nodes
  onto node 00 before sizing the box.
- **Ligand** settings are in the `ligand:` section: `resname: "AP5"`,
  `resid: 215` and `topology: examples/adk/inputs/holo/ap5a_charged.str`. The
  prep scripts read `ligand.enabled: true` and add the ligand topology to the
  build and the NAMD runs. `prep.solvate_padding` is larger than for apo.
- **Node preparation** uses serial propagation instead of the `03`-`05` arrays.
  Run `01_run_build_all.sh`, `00_create_refs.py` and `02_generate_colvars.py` as for
  apo; `01_run_build_all.sh` also writes the global box
  (`SMwST/inputs/nodes/box_dimensions.dat`) that every node reuses. Then:

  ```bash
  sbatch scripts/SMwST/prep/submit_propagation.sh results/adk/holo/Path_A examples/adk/configs/holo/path_a.yaml 24
  ```

  `START = 24` (= N-1) first relaxes the seed node 24 through steps 3-5 below.
  The seed keeps the crystal-ligand graft written by `00_stage_nodes.py
  --graft-ligand` and the `01_run_build_all.sh` build; it is not grafted again or
  rebuilt. Then `propagation_prep.py` processes nodes 23
  down to 0 in the same GPU allocation. For each of those nodes it runs these
  steps in order:

  1. grafts the ligand from node *i*+1's relaxed complex onto the apo node,
     superimposed on `ligand.grafting.superimpose_selection`
     (`af_path.smwst.grafting`);
  2. builds the node;
  3. minimizes and equilibrates it;
  4. runs a CV-restrained hold;
  5. runs the ligand pose check (`basin_check.py`).

  If the pose check fails because the pose has not yet settled, the hold is
  extended (`05_cv_equil_extend.namd`). The chain stops if the ligand pose is not
  stable. A resubmission resumes at the first node that has
  not passed. An optional node range `[START] [STOP]` (default `STOP` is 0)
  processes part of the chain; a `START` below 24 needs the seed's relaxed hold
  to exist. Per-node logs and
  basin JSONs go to `SMwST/logs/prep_propagation/`.
- **`basin_check.py`** reads its selections and thresholds from the config's
  `ligand.basin_check` section (`--config` is required; the script has no
  built-in values). On the hold trajectory it checks that the ligand pose has
  reached a plateau (`C1_pose_plateau`), that the anchor group is held by at
  least one anchor site (`C3_anchor`), and that the trap group does not stay on
  the trap site while the pocket group lies outside the node's openness band
  (`C4_trap_site`; the chain stops if this check fails). The openness band itself
  is advisory (`C5_openness_advisory`). With the AdK values the anchor group is the
  AP5A ATP-side phosphate oxygens, the anchor sites are Arg123, Arg156, Arg167,
  Lys13 and the P-loop backbone N, the trap group is the AMP-side ribose, the trap
  site is the Asp84 carboxylate, and the pocket group is the AMP-side adenine,
  measured to the Cα center of residues 30-67. For another protein-ligand system, fill in `ligand.basin_check`
  (left null in `configs/templates/`).
- **Ligand restraints**: in node preparation the ligand is restrained only
  during minimization (03) and is free afterwards; it is also free in SMwST and
  in US production. The per-image US equilibration holds its heavy atoms at k=1
  during its minimize and thermalize.
- **SMwST production** runs exactly as for apo:
  `submit_coordinator.sh results/adk/holo/Path_A examples/adk/configs/holo/path_a.yaml`.
- **Umbrella sampling** adds one step:
  `scripts/Umbrella_Sampling/prep/refresh_ligand_medoid.py --path-root
  results/adk/holo/Path_A --config examples/adk/configs/holo/path_a.yaml
  --conv-iter <C> --last-iter <L>` runs after
  `refresh_nodes_from_converged.py` and before `equil_images.py`. For each node
  it picks one real converged frame as the protein-plus-ligand start structure
  and writes `SMwST/inputs/nodes/node_NN_medoid.{coor,pdb}`; `equil_images.py`
  then starts each window from the `node_NN_medoid.coor` of the window's nearest
  node when that file exists (otherwise from `node_NN_cveq.coor`). The holo case
  `run1` uses `n_images: 100`, so pass `--config examples/adk/configs/holo/path_a.yaml
  --n-images 100` to `spline_images.py`.
  The MBAR jobs take the holo run folder:
  `run_mbar_case.sbatch results/adk/holo/Path_A run1 examples/adk/configs/holo/path_a.yaml`.
