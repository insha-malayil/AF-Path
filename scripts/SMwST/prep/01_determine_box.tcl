#!/usr/bin/env vmd -dispdev text -e
# 01_determine_box.tcl
# Loads all node PDBs and determines the global bounding box.
# Adds configurable padding on each side and writes box dimensions.
#
# Environment variables (set by 01_run_build_all.sh):
#   NODE_DIR   - directory containing node_XX_*.pdb files (SMwST/inputs/structures/)
#   NUM_NODES  - number of nodes (e.g. 25)
#   PAD        - padding in Angstroms (e.g. 15.0)
#   OUTPUT_DIR - where to write box_dimensions.dat
#
# Output: $OUTPUT_DIR/box_dimensions.dat (6 numbers: xmin ymin zmin xmax ymax zmax)

set node_dir  $env(NODE_DIR)
set num_nodes $env(NUM_NODES)
set padding   $env(PAD)
set output_dir $env(OUTPUT_DIR)

# Initialize global min/max
set global_xmin  1e10
set global_ymin  1e10
set global_zmin  1e10
set global_xmax -1e10
set global_ymax -1e10
set global_zmax -1e10

for {set i 0} {$i < $num_nodes} {incr i} {
    set pdb_file [format "%s/node_%02d*.pdb" $node_dir $i]
    # Glob to handle suffixes like node_00_A.pdb, node_01_1.pdb
    set matches [glob -nocomplain $pdb_file]
    if {[llength $matches] == 0} {
        puts "ERROR: No PDB found for node $i in $node_dir"
        quit
    }
    set pdb_file [lindex $matches 0]
    puts "Loading $pdb_file ..."

    set mol [mol new $pdb_file type pdb waitfor all]
    set sel [atomselect $mol "all"]

    set minmax [measure minmax $sel]
    set mins [lindex $minmax 0]
    set maxs [lindex $minmax 1]

    if {[lindex $mins 0] < $global_xmin} {set global_xmin [lindex $mins 0]}
    if {[lindex $mins 1] < $global_ymin} {set global_ymin [lindex $mins 1]}
    if {[lindex $mins 2] < $global_zmin} {set global_zmin [lindex $mins 2]}
    if {[lindex $maxs 0] > $global_xmax} {set global_xmax [lindex $maxs 0]}
    if {[lindex $maxs 1] > $global_ymax} {set global_ymax [lindex $maxs 1]}
    if {[lindex $maxs 2] > $global_zmax} {set global_zmax [lindex $maxs 2]}

    $sel delete
    mol delete $mol
}

# Add padding
set box_xmin [expr $global_xmin - $padding]
set box_ymin [expr $global_ymin - $padding]
set box_zmin [expr $global_zmin - $padding]
set box_xmax [expr $global_xmax + $padding]
set box_ymax [expr $global_ymax + $padding]
set box_zmax [expr $global_zmax + $padding]

set box_lx [expr $box_xmax - $box_xmin]
set box_ly [expr $box_ymax - $box_ymin]
set box_lz [expr $box_zmax - $box_zmin]

puts ""
puts "=== Global bounding box (all $num_nodes nodes) ==="
puts [format " Protein min: %8.3f %8.3f %8.3f" $global_xmin $global_ymin $global_zmin]
puts [format " Protein max: %8.3f %8.3f %8.3f" $global_xmax $global_ymax $global_zmax]
puts [format " Padding: %8.3f A per side" $padding]
puts [format " Box min: %8.3f %8.3f %8.3f" $box_xmin $box_ymin $box_zmin]
puts [format " Box max: %8.3f %8.3f %8.3f" $box_xmax $box_ymax $box_zmax]
puts [format " Box size: %8.3f x %8.3f x %8.3f A" $box_lx $box_ly $box_lz]

# Write to file
file mkdir $output_dir
set fp [open "$output_dir/box_dimensions.dat" w]
puts $fp [format "%.3f %.3f %.3f %.3f %.3f %.3f" $box_xmin $box_ymin $box_zmin $box_xmax $box_ymax $box_zmax]
close $fp

puts ""
puts "Box dimensions written to $output_dir/box_dimensions.dat"
quit
