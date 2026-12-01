#!/usr/bin/env vmd -dispdev text -e
# 01_build_psf_solvate.tcl
# Builds PSF, solvates, and ionizes ONE node.
#
# Usage: vmd -dispdev text -e 01_build_psf_solvate.tcl -args <node_index>
#
# Environment variables (set by 01_run_build_all.sh):
#   NODE_DIR     - directory containing input node PDBs (SMwST/inputs/structures/)
#   OUTPUT_DIR   - directory for output files (SMwST/inputs/nodes/)
#   TOPPAR_DIR   - directory containing CHARMM36m topology/parameter files
#   ION_CONC     - NaCl concentration in Molar (e.g. 0.15)
#   HIS_RESIDS   - space-separated HIS residue IDs to patch as HSE (from prep.his_patch_resids)
#
# Requires: box_dimensions.dat in OUTPUT_DIR (from 01_determine_box.tcl)
#
# Output (in OUTPUT_DIR/):
#   node_XX_ion.psf, node_XX_ion.pdb       - solvated + ionized system
#   node_XX_cell.dat                        - cell basis vectors for NAMD
#   node_XX_constraints.pdb                 - backbone restraint PDB

# ============================================================
# Configuration from environment
# ============================================================
set node_dir   $env(NODE_DIR)
set output_dir $env(OUTPUT_DIR)
set toppar_dir $env(TOPPAR_DIR)
set ion_conc   $env(ION_CONC)

# Parse HIS resids
if {[info exists env(HIS_RESIDS)]} {
    set his_patch_resids $env(HIS_RESIDS)
} else {
    set his_patch_resids {}
}

# ============================================================
# Parse arguments
# ============================================================
if {[llength $argv] < 1} {
    puts "Usage: vmd -dispdev text -e 01_build_psf_solvate.tcl -args <node_index>"
    quit
}
set node_idx [lindex $argv 0]
set node_label [format "node_%02d" $node_idx]
puts "=== Processing $node_label ==="

# ============================================================
# Read box dimensions
# ============================================================
set fp [open "$output_dir/box_dimensions.dat" r]
set line [gets $fp]
close $fp
set box_vals [split [string trim $line]]
set box_xmin [lindex $box_vals 0]
set box_ymin [lindex $box_vals 1]
set box_zmin [lindex $box_vals 2]
set box_xmax [lindex $box_vals 3]
set box_ymax [lindex $box_vals 4]
set box_zmax [lindex $box_vals 5]
puts [format "Box: {%.1f %.1f %.1f} to {%.1f %.1f %.1f}" $box_xmin $box_ymin $box_zmin $box_xmax $box_ymax $box_zmax]

# ============================================================
# Find the input PDB (handles suffixes like node_00_A.pdb, node_01_1.pdb)
# ============================================================
set matches [glob -nocomplain "$node_dir/${node_label}*.pdb"]
if {[llength $matches] == 0} {
    puts "ERROR: No PDB found for $node_label in $node_dir"
    quit
}
set input_pdb [lindex $matches 0]
puts "Input PDB: $input_pdb"

# ============================================================
# Step 1: Clean PDB for psfgen
# ============================================================
set clean_pdb "$output_dir/${node_label}_clean.pdb"
set mol [mol new $input_pdb type pdb waitfor all]
set sel [atomselect $mol "protein"]
$sel writepdb $clean_pdb
$sel delete
mol delete $mol
puts "Cleaned PDB: $clean_pdb"

# ============================================================
# Step 2: Build PSF with psfgen
# ============================================================
package require psfgen
resetpsf

topology "$toppar_dir/top_all36_prot.rtf"

# PDB-to-CHARMM atom name aliases
pdbalias atom ILE CD1 CD

# Create protein segment
segment PROT {
    pdb $clean_pdb
    first NTER
    last CTER
    # Rename HIS to HSE (epsilon-protonated, neutral at pH 7)
    foreach resid $his_patch_resids {
        mutate $resid HSE
    }
}

coordpdb $clean_pdb PROT
guesscoord

# Ligand segment (holo systems only)
if { [info exists env(LIGAND_ENABLED)] && $env(LIGAND_ENABLED) == "true" } {
    puts "--- Adding ligand segment ---"
    # CHARMM36 nucleic-acid topology (for a nucleotide ligand) + the ligand's own topology
    topology "$toppar_dir/top_all36_na.rtf"
    topology $env(LIGAND_TOPOLOGY)

    # Extract ligand from the grafted node PDB (not the reference)
    set lig_pdb "$output_dir/${node_label}_lig.pdb"
    set ligmol [mol new $input_pdb type pdb waitfor all]
    set ligsel [atomselect $ligmol "not protein and not water and not ion"]
    if {[$ligsel num] == 0} {
        puts "ERROR: No ligand atoms found in $input_pdb"
        $ligsel delete
        mol delete $ligmol
        quit
    }
    $ligsel writepdb $lig_pdb
    puts "Extracted [$ligsel num] ligand atoms from $input_pdb"
    $ligsel delete
    mol delete $ligmol

    segment LIG {
        pdb $lig_pdb
    }
    coordpdb $lig_pdb LIG
    guesscoord
    puts "Ligand segment LIG created from grafted node"
}

set psf_out "$output_dir/${node_label}.psf"
set pdb_out "$output_dir/${node_label}.pdb"
writepsf $psf_out
writepdb $pdb_out
puts "Built PSF: $psf_out"

# ============================================================
# Step 3: Solvate with consistent box
# ============================================================
package require solvate

# solvate creates temp files (combine.psf/pdb) in CWD, so cd to output_dir
set orig_dir [pwd]
cd $output_dir

solvate $psf_out $pdb_out \
    -minmax [list [list $box_xmin $box_ymin $box_zmin] [list $box_xmax $box_ymax $box_zmax]] \
    -o "$output_dir/${node_label}_wb"

cd $orig_dir
puts "Solvated: ${node_label}_wb"

# ============================================================
# Step 4: Add ions (neutralize + NaCl)
# ============================================================
package require autoionize

autoionize -psf "$output_dir/${node_label}_wb.psf" -pdb "$output_dir/${node_label}_wb.pdb" \
    -sc $ion_conc \
    -o "$output_dir/${node_label}_ion"
puts "Ionized: ${node_label}_ion"

# ============================================================
# Step 5: Generate cell basis vectors for NAMD
# ============================================================
set mol [mol new "$output_dir/${node_label}_ion.psf" type psf waitfor all]
mol addfile "$output_dir/${node_label}_ion.pdb" type pdb waitfor all

set all [atomselect $mol "all"]
set minmax [measure minmax $all]
set center [measure center $all]
set mins [lindex $minmax 0]
set maxs [lindex $minmax 1]

set cell_x [expr [lindex $maxs 0] - [lindex $mins 0]]
set cell_y [expr [lindex $maxs 1] - [lindex $mins 1]]
set cell_z [expr [lindex $maxs 2] - [lindex $mins 2]]

set fp [open "$output_dir/${node_label}_cell.dat" w]
puts $fp [format "cellBasisVector1 %.3f 0.0 0.0" $cell_x]
puts $fp [format "cellBasisVector2 0.0 %.3f 0.0" $cell_y]
puts $fp [format "cellBasisVector3 0.0 0.0 %.3f" $cell_z]
puts $fp [format "cellOrigin %.3f %.3f %.3f" [lindex $center 0] [lindex $center 1] [lindex $center 2]]
close $fp

puts [format "Cell: %.1f x %.1f x %.1f A" $cell_x $cell_y $cell_z]

# ============================================================
# Step 6: Create constraint PDB for backbone restraints
# ============================================================
set cons_pdb "$output_dir/${node_label}_constraints.pdb"
set all2 [atomselect $mol "all"]
$all2 set beta 0.0
set backbone [atomselect $mol "protein and backbone and noh"]
$backbone set beta 1.0
$all2 writepdb $cons_pdb

set n_total [$all num]
set n_restrained [$backbone num]
puts [format "Atoms: %d total, %d backbone restrained" $n_total $n_restrained]

$all delete; $all2 delete; $backbone delete
mol delete $mol

# Clean up intermediate files
file delete -force "$output_dir/${node_label}_wb.psf"
file delete -force "$output_dir/${node_label}_wb.pdb"
file delete -force "$output_dir/${node_label}_wb.log"
file delete -force "$output_dir/${node_label}_clean.pdb"
file delete -force "$output_dir/${node_label}_lig.pdb"

puts "=== $node_label complete ==="
quit
