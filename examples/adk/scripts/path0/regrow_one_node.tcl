#!/usr/bin/env vmd -dispdev text -e
# regrow_one_node.tcl
# Runs psfgen guesscoord on a backbone-only PDB to regrow sidechain heavy atoms
# + hydrogens, then writes a HEAVY-ATOM-ONLY PDB back to the input location.
#
# Output format matches Path A's per-node input PDB (heavy atoms only, segID PROT).
# Hydrogens are filtered out so that `01_determine_box.tcl` (which runs on these
# files) sizes the bounding box from the same atom set as Path A.
#
# Usage:
#   vmd -dispdev text -e regrow_one_node.tcl -args <input_pdb> <toppar_dir>
#
# The input_pdb is OVERWRITTEN with the regrown heavy-atom PDB.

if {[llength $argv] < 2} {
    puts "Usage: vmd -dispdev text -e regrow_one_node.tcl -args <input_pdb> <toppar_dir>"
    quit
}
set input_pdb [lindex $argv 0]
set toppar_dir [lindex $argv 1]

# HIS resids to patch as HSE (epsilon-protonated). For AdK apo: residues 126, 134, 172.
set his_patch_resids {126 134 172}

puts "=== Regrowing heavy atoms for $input_pdb ==="

# ============================================================
# Step 1: Clean PDB for psfgen (protein only, copy to tmp)
# ============================================================
set tmp_clean "${input_pdb}.regrow_clean.pdb"
set mol [mol new $input_pdb type pdb waitfor all]
set sel [atomselect $mol "protein"]
$sel writepdb $tmp_clean
$sel delete
mol delete $mol

# ============================================================
# Step 2: Build PSF with psfgen + guesscoord
# ============================================================
package require psfgen
resetpsf

topology "$toppar_dir/top_all36_prot.rtf"
pdbalias atom ILE CD1 CD

segment PROT {
    pdb $tmp_clean
    first NTER
    last CTER
    foreach resid $his_patch_resids {
        mutate $resid HSE
    }
}

coordpdb $tmp_clean PROT
guesscoord

set tmp_psf "${input_pdb}.regrow.psf"
set tmp_full "${input_pdb}.regrow_full.pdb"
writepsf $tmp_psf
writepdb $tmp_full

# ============================================================
# Step 3: Filter to non-hydrogen atoms, write back to input_pdb
# ============================================================
mol delete top
set mol2 [mol new $tmp_psf type psf waitfor all]
mol addfile $tmp_full type pdb waitfor all $mol2
set heavy [atomselect $mol2 "protein and noh"]
$heavy writepdb $input_pdb
puts "Wrote [$heavy num] heavy atoms to $input_pdb"
$heavy delete
mol delete $mol2

# Cleanup temp files
file delete $tmp_clean $tmp_psf $tmp_full

puts "=== Done. ==="
quit
