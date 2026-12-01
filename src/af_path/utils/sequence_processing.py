# Adapted from AF-ClaSeq (https://github.com/enmingxing244/AF_ClaSeq),
# Copyright (c) 2024 enmingxing244, MIT License (see THIRD_PARTY_NOTICES).
"""A3M/MSA helpers: read the query and sequences, write A3M files, count sequences."""

import os
from pathlib import Path
from typing import Dict, Optional, Tuple

from .logging_utils import get_logger

logger = get_logger(__name__)

def get_query_sequence_from_a3m(a3m_file: str) -> Tuple[str, str]:
    """
    Extract the first header and sequence (query sequence) from an A3M file.

    Args:
        a3m_file: Path to the source A3M file

    Returns:
        Tuple of (header, sequence) for the query sequence

    Raises:
        FileNotFoundError: If A3M file doesn't exist
        ValueError: If A3M file is empty or malformed
    """
    if not os.path.exists(a3m_file):
        raise FileNotFoundError(f"Source A3M file not found: {a3m_file}")

    try:
        with open(a3m_file, 'r') as f:
            lines = f.readlines()

        if not lines:
            raise ValueError(f"Source A3M file is empty: {a3m_file}")

        # Find first header line
        header = None
        sequence_lines = []
        in_sequence = False

        for line in lines:
            line = line.strip()
            if not line:
                continue

            if line.startswith('>'):
                if header is not None:  # start of the second record
                    break
                header = line[1:]  # Remove '>'
                in_sequence = True
            elif in_sequence and header is not None:
                sequence_lines.append(line)

        if header is None:
            raise ValueError(f"No valid sequence found in A3M file: {a3m_file}")

        sequence = ''.join(sequence_lines)
        if not sequence:
            raise ValueError(f"Query sequence is empty in A3M file: {a3m_file}")

        return header, sequence

    except Exception as e:
        logger.error(f"Error extracting query sequence from {a3m_file}: {e}")
        raise

def read_a3m_to_dict(a3m_file_path: str) -> Dict[str, str]:
    """
    Reads an A3M file and returns a dictionary mapping headers to sequences.

    Args:
        a3m_file_path (str): Path to the A3M file.

    Returns:
        Dict[str, str]: A dictionary with headers as keys and sequences as values.

    Raises:
        FileNotFoundError: If the specified file does not exist.
        Exception: For any other errors during file processing.
    """
    try:
        sequences = {}
        current_header = None

        with open(a3m_file_path, 'r') as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue

                if line.startswith('>'):
                    # Process header line - take first part before space or tab
                    current_header = line.split()[0] if ' ' in line else line.split('\t')[0] if '\t' in line else line
                    sequences[current_header] = ''
                elif current_header is not None:
                    # Process sequence line - filter out lowercase letters (insertions)
                    sequences[current_header] += ''.join(char for char in line if not char.islower())

        return sequences
    except FileNotFoundError:
        logger.error(f"File not found: {a3m_file_path}")
        raise
    except Exception as e:
        logger.error(f"Error reading A3M file: {e}")
        raise

def write_a3m(sequences: Dict[str, str], file_path: str) -> None:
    """
    Write sequences to an A3M file in dict order, creating the parent directory.

    Args:
        sequences: Dictionary of header -> sequence ('>' is added to headers that lack it)
        file_path: Path to the output A3M file

    Raises:
        Exception: If there's an error writing the file
    """
    try:
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)

        with open(file_path, 'w') as a3m_file:
            for header, sequence in sequences.items():
                header_line = header if header.startswith('>') else f'>{header}'
                a3m_file.write(f'{header_line}\n{sequence}\n')

    except Exception as e:
        logger.error(f"Error writing A3M file: {e}")
        raise

def group_a3m_path(pdb_path: str) -> Optional[str]:
    """Path of the group A3M next to a ColabFold prediction, without checking that it exists.

    ``.../batch_1/group_100_unrelaxed_rank_001_....pdb`` -> ``.../batch_1/group_100.a3m``;
    None when the file name has no ``_unrelaxed`` part.
    """
    dirname, basename = os.path.split(pdb_path)
    group_name, sep, _ = basename.partition("_unrelaxed")
    if not sep:
        return None
    return os.path.join(dirname, f"{group_name}.a3m")


def count_sequences_in_a3m(a3m_file: str) -> int:
    """
    Count the number of sequences in an A3M file.

    Args:
        a3m_file (str): Path to the A3M file.

    Returns:
        int: Number of '>' header lines; 0 if the file is missing or unreadable
        (the error is logged).
    """
    if not os.path.exists(a3m_file):
        logger.error(f"A3M file not found: {a3m_file}")
        return 0

    try:
        count = 0
        with open(a3m_file, 'r') as file:
            for line in file:
                if line.startswith('>'):
                    count += 1

        logger.info(f"Found {count} sequences in {a3m_file}")
        return count
    except Exception as e:
        logger.error(f"Error counting sequences in A3M file: {e}")
        return 0
