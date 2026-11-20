"""peptide-sequencing: a binary-verifiable de novo peptide sequencing benchmark and RL environment.

A Verifiers v1 taskset over ProteomeTools (PRIDE PXD010595 and PXD021013, CC0): each task is one tandem mass spectrum of
a chemically synthesised peptide, given as the file ``spectrum.mgf``, and the agent answers with the peptide's sequence.
The key is the sequence that was synthesised; the oxidation state of a methionine, which synthesis does not set, is
inferred from the precursor mass and the search engine's site call. Only spectra that no other sequence explains as well
are kept, and no guess in the listed policies (a length-and-mass prior, a mass lookup, a sorted or few-order guess of the
right residues) passes any task. The reward is binary: the sequence equals the key, with I and L the same, or it does not. The benchmark is the first 1,000 test tasks
by rank.

The taskset carries no tools: a coding harness plays it in a network-free sandbox that holds the file, with Pillow and
NumPy installed. ``eval peptide-sequencing`` uses the built-in ``bash`` harness unless told otherwise.
"""

from .taskset import PeptideConfig, PeptideData, PeptideTask, PeptideTaskset

__all__ = ["PeptideConfig", "PeptideData", "PeptideTask", "PeptideTaskset"]
