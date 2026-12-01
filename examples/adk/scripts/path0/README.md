# Path 0: linear-morph control (apo AdK)

Path 0 is a control, not part of the AF-Path method. Its starting string is a straight Cartesian
morph between the two crystal structures (4AKE open, 1AKE closed), with no AlphaFold sampling and no
node selection. Everything after the starting string (SMwST, umbrella sampling, MBAR) uses the normal
pipeline with `examples/adk/configs/apo/path_0.yaml`.

Run from the repository root.

1. **Morph frames.** `python examples/adk/scripts/path0/build_linear_morph.py examples/adk/configs/apo/path_0.yaml`
   - Settings: the `linear_morph:` block of the config (25 frames, backbone atoms N/CA/C/O).
   - The closed crystal is superposed onto the open one on all 214 Cα (Kabsch) before interpolating, so
     frames differ only in conformation: frame k = (1 − k/24)·open + (k/24)·closed, k = 0…24.
   - Writes the 25 backbone-only `node_NN.pdb`, the initial string (θ_NMP, θ_LID) and the Cα endpoint
     references used by the endpoint anchor.
2. **Topology files.** `python scripts/SMwST/prep/00_create_refs.py results/adk/apo/Path_0 examples/adk/configs/apo/path_0.yaml`
   - Copies the CHARMM files into `SMwST/inputs/toppar/` and writes the two Cα endpoint references.
3. **Heavy atoms.** `bash examples/adk/scripts/path0/regrow_heavy_atoms.sh results/adk/apo/Path_0`
   - Backs up the backbone-only frames, then psfgen `guesscoord` rebuilds the missing atoms
     (HIS 126, 134, 172 as HSE) and writes heavy atoms only, like the other paths' input PDBs.
   - Needs VMD (set `AFPATH_VMD`, see `configs/site.example.sh`).
4. **Everything after:** the standard pipeline with `examples/adk/configs/apo/path_0.yaml`
   (`scripts/SMwST/prep/01_run_build_all.sh`, then `02_generate_colvars.py` as in
   `examples/adk/README.md`, the minimize, equilibrate and CV-equilibration chain, the SMwST
   coordinator, umbrella sampling). `00_create_refs.py` already ran in step 2. SMwST ran 150 iterations. Umbrella sampling uses 100 images
   (`--n-images 100`). The paper's PMF was computed from 15 ns of sampling per window,
   keeping the last 5 ns (10-15 ns).
