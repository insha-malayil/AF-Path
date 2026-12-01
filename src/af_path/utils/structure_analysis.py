# Adapted from AF-ClaSeq (https://github.com/enmingxing244/AF_ClaSeq),
# Copyright (c) 2024 enmingxing244, MIT License (see THIRD_PARTY_NOTICES).
"""Per-structure geometric metrics for PDB files.

``StructureAnalyzer`` computes, for each PDB, the metrics listed in a CV-definition
JSON: residue-group distances, domain angles, group pseudo-dihedrals, backbone phi
angles, CA and all-atom RMSD to a reference, weighted
composite metrics, and mean pLDDT (read from the CA B-factor column).
``process_pdbs_parallel`` applies this to many PDBs with joblib.
``load_filter_modes`` reads the definition JSON.
"""
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from Bio.PDB import PDBParser, Superimposer
from joblib import Parallel, delayed
from tqdm import tqdm

from .logging_utils import get_logger
from .sequence_processing import count_sequences_in_a3m, group_a3m_path

logger = get_logger(__name__)


class StructureAnalyzer:
    """
    A class to perform structural analysis on PDB files, including angle calculation,
    residue distance measurement, RMSD computation, and pLDDT processing.
    """

    def __init__(self):
        """Initialize the StructureAnalyzer with a PDB parser."""
        self.pdb_parser = PDBParser(QUIET=True)

    @staticmethod
    def _resolve_chain(structure: Any, chain_id: Optional[str]) -> str:
        """Chain to read in model 0: ``chain_id`` if given; otherwise "A" when present,
        else the only chain (e.g. a single-chain PDB labeled P or X). A multi-chain
        structure without chain A keeps "A", so lookups in it fail."""
        if chain_id is not None:
            return chain_id
        if 0 not in structure:
            return "A"
        chain_ids = [chain.id for chain in structure[0]]
        if "A" not in chain_ids and len(chain_ids) == 1:
            return chain_ids[0]
        return "A"

    def calculate_com(self, atoms: Sequence[Any]) -> np.ndarray:
        """
        Calculate the center of mass for a list of atoms.

        Args:
            atoms: Sequence of atom objects.

        Returns:
            Center of mass coordinates.

        Raises:
            ValueError: If no atoms provided.
        """
        if not atoms:
            raise ValueError("No atoms provided for center of mass calculation.")
            
        coordinates = np.array([atom.get_coord() for atom in atoms])
        masses = np.array([atom.mass for atom in atoms])
        return np.average(coordinates, axis=0, weights=masses)

    def calculate_angle(
        self,
        pdb_file: str | Path,
        domain1_indices: Sequence[int],
        domain2_indices: Sequence[int],
        hinge_indices: Sequence[int],
        atom_name: Optional[str] = None,
        atom_name2: Optional[str] = None,
        atom_name_hinge: Optional[str] = None,
    ) -> float:
        """
        Calculate the angle between two domains using their centers of mass and a hinge point.

        Args:
            pdb_file: Path to the PDB file.
            domain1_indices: Residue indices for domain 1.
            domain2_indices: Residue indices for domain 2. 
            hinge_indices: Residue indices for the hinge.
            atom_name: Per-residue atom for domain 1 (None = all atoms, mass-weighted).
            atom_name2: Override for domain 2 (default: atom_name).
            atom_name_hinge: Override for the hinge (default: atom_name).

        Returns:
            Angle in degrees.

        Raises:
            ValueError: If a group has no atoms, or the requested atom (``atom_name`` /
                ``atom_name2`` / ``atom_name_hinge``) is absent from a residue. Any other
                error is logged and re-raised.
        """
        try:
            structure = self.pdb_parser.get_structure("Protein", pdb_file)

            domain1_atoms = self.get_atoms_from_residue_indices(
                structure, domain1_indices, atom_name=atom_name)
            domain2_atoms = self.get_atoms_from_residue_indices(
                structure, domain2_indices,
                atom_name=atom_name if atom_name2 is None else atom_name2)
            hinge_atoms = self.get_atoms_from_residue_indices(
                structure, hinge_indices,
                atom_name=atom_name if atom_name_hinge is None else atom_name_hinge)

            com_domain1 = self.calculate_com(domain1_atoms)
            com_domain2 = self.calculate_com(domain2_atoms)
            com_hinge = self.calculate_com(hinge_atoms)

            v1 = com_domain1 - com_hinge
            v2 = com_domain2 - com_hinge
            
            # Normalize vectors for more stable calculation
            v1_norm = v1 / np.linalg.norm(v1)
            v2_norm = v2 / np.linalg.norm(v2)
            
            cos_angle = np.dot(v1_norm, v2_norm)
            angle_rad = np.arccos(np.clip(cos_angle, -1.0, 1.0))
            return np.degrees(angle_rad)

        except Exception as e:
            logger.error(f"Error calculating angle: {e}")
            raise

    def calculate_dihedral_angle(self, atom1, atom2, atom3, atom4) -> Optional[float]:
        """
        Calculate dihedral angle between four atoms.

        The dihedral angle is the angle between two planes:
        - Plane 1: defined by atoms 1, 2, 3
        - Plane 2: defined by atoms 2, 3, 4

        Args:
            atom1, atom2, atom3, atom4: Atom objects with .coord attribute

        Returns:
            Dihedral angle in degrees (0 to 360)
        """
        try:
            coords = [atom.get_coord() for atom in [atom1, atom2, atom3, atom4]]

            v1 = coords[0] - coords[1]  # atom2 -> atom1
            v2 = coords[2] - coords[1]  # atom2 -> atom3
            v3 = coords[2] - coords[3]  # atom4 -> atom3

            n1 = np.cross(v1, v2)  # Normal to plane 1-2-3
            n2 = np.cross(v2, v3)  # Normal to plane 2-3-4

            n1_norm = np.linalg.norm(n1)
            n2_norm = np.linalg.norm(n2)

            if n1_norm == 0 or n2_norm == 0:
                logger.warning("Cannot calculate dihedral angle: atoms are collinear")
                return None

            n1 = n1 / n1_norm
            n2 = n2 / n2_norm

            cos_angle = np.clip(np.dot(n1, n2), -1.0, 1.0)
            angle = np.arccos(cos_angle)

            # Determine sign of angle using triple scalar product
            # Sign is determined by the orientation of v2 relative to the cross product n1 x n2
            cross_product = np.cross(n1, n2)
            sign = np.sign(np.dot(v2, cross_product))

            dihedral_deg = np.degrees(angle) * sign

            # Map to [0, 360)
            while dihedral_deg < 0:
                dihedral_deg += 360
            while dihedral_deg >= 360:
                dihedral_deg -= 360

            return dihedral_deg

        except Exception as e:
            logger.error(f"Error calculating dihedral angle: {e}")
            return None

    def calculate_phi_angle(self, pdb_path: str, residue_number: int, chain_id: Optional[str] = None) -> Optional[float]:
        """
        Calculate phi dihedral angle for a specific residue.

        Phi angle is defined as: C(i-1) - N(i) - CA(i) - C(i)

        Args:
            pdb_path: Path to PDB file
            residue_number: Residue number to calculate phi angle for
            chain_id: Chain identifier (default None = "A", or the only chain; see ``_resolve_chain``)

        Returns:
            Phi angle in degrees (0 to 360) or None if calculation fails
        """
        try:
            structure = self.pdb_parser.get_structure('protein', pdb_path)
            chain_id = self._resolve_chain(structure, chain_id)
            chain = structure[0][chain_id]

            if residue_number not in [res.get_id()[1] for res in chain.get_residues()]:
                logger.warning(f"Residue {residue_number} not found in chain {chain_id}")
                return None

            current_residue = chain[residue_number]

            # Previous residue supplies C(i-1)
            prev_residue_num = residue_number - 1
            if prev_residue_num not in [res.get_id()[1] for res in chain.get_residues()]:
                logger.warning(f"Previous residue {prev_residue_num} not found - cannot calculate phi for first residue")
                return None

            prev_residue = chain[prev_residue_num]

            try:
                c_prev = prev_residue['C']
                n_curr = current_residue['N']
                ca_curr = current_residue['CA']
                c_curr = current_residue['C']
            except KeyError as e:
                logger.warning(f"Missing backbone atom for phi calculation at residue {residue_number}: {e}")
                return None

            phi_angle = self.calculate_dihedral_angle(c_prev, n_curr, ca_curr, c_curr)

            if phi_angle is not None:
                logger.debug(f"Phi angle for residue {residue_number}: {phi_angle:.2f}°")

            return phi_angle

        except Exception as e:
            logger.error(f"Error calculating phi angle for residue {residue_number}: {e}")
            return None

    def calculate_residue_distance(
        self,
        pdb_file: str | Path,
        chain_id: Optional[str],
        residue_indices1: Sequence[int],
        residue_indices2: Sequence[int],
        atom_name: Optional[str] = None,
        atom_name2: Optional[str] = None,
    ) -> Optional[float]:
        """
        Calculate the distance between two sets of residues in a specific chain.

        Args:
            pdb_file: Path to the PDB file.
            chain_id: Chain identifier (None = "A", or the only chain; see ``_resolve_chain``).
            residue_indices1: Residue indices for the first set.
            residue_indices2: Residue indices for the second set.
            atom_name: Use ONLY this atom per residue (e.g. "CA"), matching the group
                the colvars writer emits. Default None = all-atom mass-weighted COM.
                See ``get_residue_center``.
            atom_name2: Override for the second set (default: atom_name).

        Returns:
            Distance between residue centers or None if calculation fails.
        """
        try:
            structure = self.pdb_parser.get_structure("Protein", pdb_file)
            center1 = self.get_residue_center(
                structure, chain_id, residue_indices1, atom_name=atom_name
            )
            center2 = self.get_residue_center(
                structure, chain_id, residue_indices2,
                atom_name=atom_name if atom_name2 is None else atom_name2,
            )

            if center1 is not None and center2 is not None:
                return float(np.linalg.norm(center1 - center2))
            return None

        except ValueError:
            raise
        except Exception as e:
            logger.error(f"Error calculating residue distance: {e}")
            return None

    def calculate_ca_rmsd(
        self,
        reference_pdb: str | Path,
        target_pdb: str | Path,
        superposition_indices: Sequence[int],
        rmsd_indices: Sequence[int],
        chain_id: Optional[str] = None
    ) -> float:
        """
        Calculate the RMSD of CA atoms between reference and target PDB for specified residues.
        The residue sets for superimposition may or may not be the same as the RMSD calculating residue indices

        Args:
            reference_pdb: Path to the reference PDB file.
            target_pdb: Path to the target PDB file.
            superposition_indices: Residue indices used for superposition.
            rmsd_indices: Residue indices used for RMSD calculation.
            chain_id: Chain identifier. Default None = "A", or the only chain, resolved
                separately for the reference and the target (see ``_resolve_chain``).

        Returns:
            RMSD value (Å), or NaN if no CA atoms are found for superposition or RMSD.

        Raises:
            Exception: Any parsing or superposition error, re-raised after logging.
        """
        try:
            ref_structure = self.pdb_parser.get_structure("reference", reference_pdb)
            target_structure = self.pdb_parser.get_structure("target", target_pdb)
            ref_sup_atoms = self._ca_atoms(ref_structure, chain_id,superposition_indices)
            target_sup_atoms = self._ca_atoms(target_structure, chain_id,superposition_indices)

            if not ref_sup_atoms or not target_sup_atoms:
                logger.warning("No CA atoms found for superposition.")
                return float('nan')

            super_imposer = Superimposer()
            super_imposer.set_atoms(ref_sup_atoms, target_sup_atoms)
            super_imposer.apply(target_structure.get_atoms())

            ref_rmsd_atoms = self._ca_atoms(ref_structure, chain_id,rmsd_indices)
            target_rmsd_atoms = self._ca_atoms(target_structure, chain_id,rmsd_indices)

            if not ref_rmsd_atoms or not target_rmsd_atoms:
                logger.warning("No CA atoms found for RMSD calculation.")
                return float('nan')

            return self._calculate_rmsd(ref_rmsd_atoms, target_rmsd_atoms)

        except Exception as e:
            logger.error(f"Error calculating CA RMSD: {e}")
            raise

    def _calculate_rmsd(self, atoms1: Sequence[Any], atoms2: Sequence[Any]) -> float:
        """Helper method to calculate RMSD between two lists of atoms."""
        if len(atoms1) != len(atoms2):
            raise ValueError("Atom lists must have same length")
        
        coords1 = np.array([a.get_coord() for a in atoms1])
        coords2 = np.array([a.get_coord() for a in atoms2])
        diff = coords1 - coords2
        return np.sqrt(np.mean(np.sum(diff * diff, axis=1)))

    def _ca_atoms(self, structure: Any, chain_id: Optional[str], indices: Sequence[int]) -> List[Any]:
        """CA atoms of the given residues in chain_id; a missing residue is skipped with a warning."""
        chain = self._resolve_chain(structure, chain_id)
        atoms = []
        for res_id in indices:
            try:
                res = structure[0][chain][res_id]
                atoms.append(res["CA"])
            except KeyError:
                logger.warning(f"Residue {res_id} not found. Skipping.")
        return atoms
    
    def calculate_all_atom_rmsd(
        self,
        reference_pdb: str | Path,
        target_pdb: str | Path,
        superposition_indices: Sequence[int],
        rmsd_indices: Sequence[int],
        chain_id: Optional[str] = None
    ) -> float:
        """
        Superimpose on the CA atoms of superposition_indices, then compute RMSD over the
        heavy atoms (matched by name) of rmsd_indices.

        Args:
            reference_pdb: Path to the reference PDB file.
            target_pdb: Path to the target PDB file.
            superposition_indices: Residue indices used for superposition.
            rmsd_indices: Residue indices used for RMSD calculation.
            chain_id: Chain identifier. Default None = "A", or the only chain, resolved
                separately for the reference and the target (see ``_resolve_chain``).

        Returns:
            RMSD value (Å), or NaN if no CA atoms, residues or matching heavy atoms
            are found.

        Raises:
            Exception: Any parsing or superposition error, re-raised after logging.
        """
        try:
            ref_structure = self.pdb_parser.get_structure("reference", reference_pdb)
            target_structure = self.pdb_parser.get_structure("target", target_pdb)

            def get_residues(structure, indices):
                """Get residues by indices, ensuring they exist."""
                chain = self._resolve_chain(structure, chain_id)
                residues = {}
                for res_id in indices:
                    try:
                        res = structure[0][chain][res_id]
                        residues[res_id] = res
                    except KeyError:
                        logger.warning(f"Residue {res_id} not found. Skipping.")
                return residues

            # Use CA atoms for superposition
            ref_sup_atoms = self._ca_atoms(ref_structure, chain_id,superposition_indices)
            target_sup_atoms = self._ca_atoms(target_structure, chain_id,superposition_indices)

            if not ref_sup_atoms or not target_sup_atoms:
                logger.warning("No CA atoms found for superposition.")
                return float('nan')

            super_imposer = Superimposer()
            super_imposer.set_atoms(ref_sup_atoms, target_sup_atoms)
            super_imposer.apply(target_structure.get_atoms())

            ref_residues = get_residues(ref_structure, rmsd_indices)
            target_residues = get_residues(target_structure, rmsd_indices)
            
            if not ref_residues or not target_residues:
                logger.warning("No residues found for RMSD calculation.")
                return float('nan')
            
            # Match atoms between reference and target residues
            matched_ref_atoms = []
            matched_target_atoms = []
            
            # Process only residues that exist in both structures
            common_res_ids = set(ref_residues.keys()) & set(target_residues.keys())
            
            for res_id in sorted(common_res_ids):
                ref_res = ref_residues[res_id]
                target_res = target_residues[res_id]
                
                # Create atom name sets for this residue pair
                ref_atom_names = {atom.get_name() for atom in ref_res}
                target_atom_names = {atom.get_name() for atom in target_res}
                
                # Find common atom names (excluding hydrogens)
                common_atom_names = ref_atom_names & target_atom_names
                heavy_atom_names = {name for name in common_atom_names if not name.startswith('H')}
                
                # Match heavy atoms by name
                for atom_name in sorted(heavy_atom_names):
                    ref_atom = ref_res[atom_name]
                    target_atom = target_res[atom_name]
                    matched_ref_atoms.append(ref_atom)
                    matched_target_atoms.append(target_atom)
            
            if not matched_ref_atoms or not matched_target_atoms:
                logger.warning("No matching heavy atoms found for RMSD calculation.")
                return float('nan')
            
            logger.debug(f"Matched {len(matched_ref_atoms)} heavy atoms across {len(common_res_ids)} residues")
                
            return self._calculate_rmsd(matched_ref_atoms, matched_target_atoms)

        except Exception as e:
            logger.error(f"Error calculating all-atom RMSD: {e}")
            raise

    def plddt_process(self,
                     pdb_file_path: str | Path,
                     residue_indices: Sequence[int]) -> Optional[float]:
        """
        Calculate the average pLDDT score for specified residues in a PDB file.

        Args:
            pdb_file_path: Path to the PDB file.
            residue_indices: Residue indices to consider.

        Returns:
            Average pLDDT score or None if not available.
        """
        try:
            b_factors = []
            residue_set = set(residue_indices)
            
            with open(pdb_file_path) as pdb_file:
                for line in pdb_file:
                    if line.startswith("ATOM") and line[12:16].strip() == "CA":
                        residue_index = int(line[22:26])
                        if residue_index in residue_set:
                            b_factors.append(float(line[60:66]))

            return float(np.mean(b_factors)) if b_factors else None
            
        except Exception as e:
            logger.error(f"Error processing pLDDT for {pdb_file_path}: {e}")
            return None

    def calculate_group_dihedral(
        self,
        pdb_path: str,
        groups: Sequence[Sequence[int]],
        chain_id: Optional[str] = None,
        atom_names: Optional[Sequence[Optional[str]]] = None,
    ) -> Optional[float]:
        """Pseudo-dihedral, in degrees, over the centers of four residue groups.

        Each group's center is its mass-weighted center (equal to the center of geometry
        when every atom in a group has the same mass, e.g. atom_name="CA"). Group order
        sets the sign and must match the order ``af_path.smwst.colvars.geometric`` emits;
        the two MUST stay in step, or the emitted restraint center and this offline value
        disagree.

        Returns None if any group is empty or an atom is missing.
        """
        if len(groups) != 4:
            raise ValueError(
                f"a dihedral needs exactly 4 residue groups, got {len(groups)}"
            )
        if atom_names is None:
            atom_names = [None] * 4

        try:
            structure = self.pdb_parser.get_structure('protein', pdb_path)
        except Exception as e:
            logger.error(f"Error parsing {pdb_path} for dihedral: {e}")
            return None

        centres = []
        for grp, atom in zip(groups, atom_names):
            c = self.get_residue_center(structure, chain_id, list(grp), atom_name=atom)
            if c is None:
                return None
            centres.append(np.asarray(c, dtype=float))

        p0, p1, p2, p3 = centres
        b0, b1, b2 = p1 - p0, p2 - p1, p3 - p2
        n1, n2 = np.cross(b0, b1), np.cross(b1, b2)
        norm_b1 = np.linalg.norm(b1)
        if norm_b1 == 0 or np.linalg.norm(n1) == 0 or np.linalg.norm(n2) == 0:
            logger.error(f"Degenerate dihedral geometry in {pdb_path}")
            return None
        m = np.cross(n1, b1 / norm_b1)
        return float(np.degrees(np.arctan2(np.dot(m, n2), np.dot(n1, n2))))

    def get_residue_center(
        self,
        structure: Any,
        chain_id: Optional[str],
        residue_indices: Sequence[int],
        atom_name: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """
        Calculate the center of mass for a set of residues in a specific chain.

        Args:
            structure: Parsed PDB structure.
            chain_id: Chain identifier (None = "A", or the only chain; see ``_resolve_chain``).
            residue_indices: Residue indices.
            atom_name: If given, use ONLY this atom from each residue (e.g. "CA"),
                matching the atom group ``smwst/colvars/geometric.py`` emits. Default
                None = every atom, mass-weighted (as used by the enrichment landscape
                metrics).

                Pass the same atom name the colvar uses whenever the value will become
                a restraint ``center``; otherwise the restraint targets a value the
                colvar cannot produce.

        Returns:
            Center of mass coordinates or None if residues not found.

        Raises:
            ValueError: If ``atom_name`` is given but absent from a requested residue
                (no silent fallback to all atoms).
        """
        chain_id = self._resolve_chain(structure, chain_id)
        try:
            atoms = []
            for res_index in residue_indices:
                try:
                    residue = structure[0][chain_id][res_index]
                except KeyError:
                    logger.error(f"Residue {res_index} not found in chain {chain_id}")
                    return None
                if atom_name is None:
                    atoms.extend(list(residue.get_atoms()))
                else:
                    if atom_name not in residue:
                        raise ValueError(
                            f"Atom {atom_name!r} not present in residue {res_index} "
                            f"({residue.get_resname()}) of chain {chain_id}. Refusing to "
                            "fall back to all-atom COM: the CV is defined on this atom only."
                        )
                    atoms.append(residue[atom_name])

            return self.calculate_com(atoms) if atoms else None

        except ValueError:
            raise
        except Exception as e:
            logger.error(f"Error calculating residue center: {e}")
            return None

    def get_atoms_from_residue_indices(
        self,
        structure: Any,
        residue_indices: Sequence[int],
        atom_name: Optional[str] = None,
    ) -> List[Any]:
        """
        Retrieve atoms from specified residue indices in a structure.

        Args:
            structure: Parsed PDB structure.
            residue_indices: Residue indices.
            atom_name: If given, take ONLY this atom per residue (e.g. "CA"), matching
                the group the colvars writer emits. Default None = every atom.

        Returns:
            List of atom objects.

        Raises:
            ValueError: If ``atom_name`` is given but absent from a matched residue.
        """
        residue_set = set(residue_indices)
        atoms = []
        for residue in structure.get_residues():
            if residue.get_id()[1] not in residue_set:
                continue
            if atom_name is None:
                atoms.extend(list(residue.get_atoms()))
            elif atom_name in residue:
                atoms.append(residue[atom_name])
            else:
                raise ValueError(
                    f"Atom {atom_name!r} not present in residue "
                    f"{residue.get_id()[1]} ({residue.get_resname()}). Refusing to fall "
                    "back to all-atom COM: the CV is defined on this atom only."
                )
        return atoms

    def process_single_pdb(self, 
                          pdb_path: str, 
                          filter_criteria: List[Dict[str, Any]], 
                          basics: Dict[str, Any], 
                          plddt_threshold: float = 0,
                          composite_metrics: Optional[List[Dict[str, Any]]] = None) -> Optional[Dict[str, Any]]:
        """
        Process a single PDB file and extract metrics based on filter criteria.
        
        Args:
            pdb_path: Path to the PDB file
            filter_criteria: List of criteria for filtering structures
            basics: Basic configuration parameters
            plddt_threshold: Minimum pLDDT score threshold
            composite_metrics: Optional list of composite metric definitions
            
        Returns:
            Dictionary of metrics or None if processing fails or pLDDT below threshold
        """
        try:
            # Extract full index range for pLDDT calculation
            full_indices = self._extract_indices_from_spec(basics.get('full_index'))
            if not full_indices:
                logger.warning(f"No valid indices defined for pLDDT calculation in {pdb_path}")
                return None
                
            plddt = self.plddt_process(pdb_path, full_indices)
            
            if not plddt:
                logger.warning(f"Could not calculate pLDDT for {pdb_path}")
                return None
                
            if plddt <= plddt_threshold:
                return None
                
            result = {'PDB': pdb_path, 'plddt': plddt}

            # Sequence count from the sibling ColabFold .a3m, if present
            a3m_file = group_a3m_path(pdb_path)
            if a3m_file is not None and os.path.exists(a3m_file):
                result['seq_count'] = count_sequences_in_a3m(a3m_file)
            
            for criterion in filter_criteria:
                metric_name = criterion['name']
                criterion_type = criterion['type']
                
                # Optional: restrict each group to one named atom (e.g. "CA"), matching
                # the atom group the colvars writer emits. Omitted = all-atom mass-weighted
                # COM. Set it whenever this value becomes a restraint center, or the
                # restraint targets a value the colvar cannot produce.
                # `atom_name` applies to every group; the per-group `<key>_atom` keys --
                # the SAME names smwst/colvars/geometric.py reads -- override it, so a CV
                # with a different atom at each end (e.g. set1_atom "CB", set2_atom "CA")
                # is expressed identically offline and in the emitted colvar.
                atom_name = criterion.get('atom_name')

                def _group_atom(key: str) -> Optional[str]:
                    return criterion.get(f'{key}_atom', atom_name)

                if criterion_type == 'distance':
                    distance = self.calculate_residue_distance(
                        pdb_path, None,
                        criterion['indices']['set1'],
                        criterion['indices']['set2'],
                        atom_name=_group_atom('set1'),
                        atom_name2=_group_atom('set2'),
                    )
                    result[metric_name] = distance

                elif criterion_type == 'angle':
                    angle = self.calculate_angle(
                        pdb_path,
                        criterion['indices']['domain1'],
                        criterion['indices']['domain2'],
                        criterion['indices']['hinge'],
                        atom_name=_group_atom('domain1'),
                        atom_name2=_group_atom('domain2'),
                        atom_name_hinge=_group_atom('hinge'),
                    )
                    result[metric_name] = angle
                    
                elif criterion_type in ('rmsd', 'all_atom_rmsd'):
                    sup_indices = self._extract_indices_from_spec(
                        criterion.get('superposition_indices'),
                        full_indices
                    )
                    rmsd_indices = self._extract_indices_from_spec(
                        criterion.get('rmsd_indices'),
                        full_indices
                    )
                    
                    if criterion_type == 'all_atom_rmsd':
                        rmsd = self.calculate_all_atom_rmsd(
                            criterion['ref_pdb'],
                            pdb_path,
                            sup_indices,
                            rmsd_indices,
                            chain_id=None
                        )
                    else:
                        rmsd = self.calculate_ca_rmsd(
                            criterion['ref_pdb'],
                            pdb_path,
                            sup_indices,
                            rmsd_indices,
                            chain_id=None
                        )
                    
                    result[metric_name] = rmsd
                    
                elif criterion_type == 'dihedral':
                    # Four ordered residue groups -> pseudo-dihedral of their centers.
                    # Group order is the sign convention and must match the order
                    # smwst/colvars/geometric.py emits.
                    idx = criterion['indices']
                    keys = ('group1', 'group2', 'group3', 'group4')
                    missing = [k for k in keys if k not in idx]
                    if missing:
                        logger.error(
                            f"Dihedral CV {metric_name!r} is missing {missing}; "
                            f"it needs indices group1..group4"
                        )
                        result[metric_name] = None
                        continue
                    result[metric_name] = self.calculate_group_dihedral(
                        pdb_path,
                        [idx[k] for k in keys],
                        chain_id=None,
                        atom_names=[_group_atom(k) for k in keys],
                    )

                elif criterion_type == 'phi_angle':
                    residue_num = criterion['indices']
                    # Ensure indices is a single integer, not a set or list
                    if isinstance(residue_num, (set, list)):
                        if len(residue_num) == 1:
                            residue_num = next(iter(residue_num))
                        else:
                            logger.error(f"Phi angle calculation requires exactly one residue, got {len(residue_num)}: {residue_num}")
                            result[metric_name] = None
                            continue

                    phi_angle = self.calculate_phi_angle(pdb_path, residue_num)
                    result[metric_name] = phi_angle
            
            # Calculate composite metrics if specified
            if composite_metrics:
                for composite in composite_metrics:
                    composite_value = self._calculate_composite_metric(result, composite)
                    if composite_value is not None:
                        result[composite['name']] = composite_value

            return result
        except Exception as e:
            logger.error(f"Error processing {pdb_path}: {str(e)}")
            return None
    
    def _extract_indices_from_spec(self, indices_spec, default_indices=None):
        """Extract indices from specification or use defaults."""
        if not indices_spec:
            return default_indices
            
        if isinstance(indices_spec, list):
            result = []
            for range_dict in indices_spec:
                result.extend(range(range_dict['start'], range_dict['end']+1))
            return result
        else:
            return list(range(indices_spec['start'], indices_spec['end'] + 1))
    
    def _calculate_composite_metric(self, metrics: Dict[str, Any], composite_spec: Dict[str, Any]) -> Optional[float]:
        """
        Calculate a composite metric from weighted sum of component metrics.
        
        Args:
            metrics: Dictionary of calculated metrics
            composite_spec: Composite metric specification with structure:
                {
                    "name": "composite_metric_name",
                    "components": [
                        {"metric": "metric1", "weight": 0.7},
                        {"metric": "metric2", "weight": 0.3}
                    ]
                }
                
        Returns:
            Composite metric value or None if component metrics missing
        """
        try:
            composite_value = 0.0
            total_weight = 0.0
            
            for component in composite_spec.get('components', []):
                metric_name = component['metric']
                weight = component['weight']
                
                if metric_name not in metrics:
                    logger.warning(f"Component metric '{metric_name}' not found for composite '{composite_spec['name']}'")
                    return None
                
                metric_value = metrics[metric_name]
                if metric_value is None or np.isnan(metric_value):
                    logger.warning(f"Component metric '{metric_name}' has invalid value for composite '{composite_spec['name']}'")
                    return None
                
                composite_value += weight * metric_value
                total_weight += weight
            
            # Normalize if weights don't sum to 1
            if total_weight > 0 and abs(total_weight - 1.0) > 1e-6:
                composite_value /= total_weight
                
            return composite_value
            
        except Exception as e:
            logger.error(f"Error calculating composite metric '{composite_spec.get('name', 'unknown')}': {e}")
            return None
        
    def process_pdbs_parallel(self, 
                             pdb_files: List[str | Path],
                             filter_criteria: List[Dict[str, Any]],
                             basics: Dict[str, Any],
                             plddt_threshold: float = 0,
                             n_jobs: Optional[int] = None,
                             composite_metrics: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        Process multiple PDB files in parallel using joblib.
        
        Args:
            pdb_files: List of PDB file paths to process
            filter_criteria: List of criteria for filtering and calculation
            basics: Basic information required for calculations
            plddt_threshold: Minimum pLDDT score threshold
            n_jobs: Number of parallel jobs; None = default_n_jobs(), -1 = all cores
            composite_metrics: Optional list of composite metric definitions

        Returns:
            Dictionary mapping PDB file paths to their analysis results
        """
        n_jobs = default_n_jobs(n_jobs)
        logger.info(f'Processing {len(pdb_files)} PDB files in parallel with {n_jobs} jobs')
        
        # Create a fresh analyzer instance for each parallel job
        def process_single_with_fresh_analyzer(pdb_path):
            analyzer = StructureAnalyzer()
            return str(pdb_path), analyzer.process_single_pdb(
                str(pdb_path), filter_criteria, basics, plddt_threshold, composite_metrics
            )
        
        parallel_results = Parallel(n_jobs=n_jobs)(
            delayed(process_single_with_fresh_analyzer)(pdb_file)
            for pdb_file in tqdm(pdb_files, desc="Analyzing structures", unit="structure")
        )
        
        # Drop PDBs that failed or fell below the pLDDT threshold
        analysis_results = {}
        for pdb_path, result in parallel_results:
            if result is not None:
                analysis_results[pdb_path] = result
        
        logger.info(f'Successfully analyzed {len(analysis_results)} structures in parallel')
        return analysis_results


def default_n_jobs(n_jobs: Optional[int] = None) -> int:
    """Worker count for joblib: ``n_jobs`` when set, else $SLURM_CPUS_PER_TASK, else 4."""
    if n_jobs is None:
        return int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    return int(n_jobs)


def load_filter_modes(file_path: str | Path) -> Dict:
    """
    Load filter modes from a JSON file.

    Args:
        file_path: Path to the JSON file containing filter modes.

    Returns:
        The loaded filter modes.
    """
    with open(file_path) as f:
        return json.load(f)
