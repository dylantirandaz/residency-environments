"""patchseq-spike-times: a binary-verifiable spike-timing benchmark and RL environment.

A Verifiers v1 taskset over the mouse motor cortex Patch-seq recordings of Scala et al. 2021 (DANDI 000008, CC BY 4.0):
6,833 whole-cell current-clamp sweeps of 1,197 neurons from 262 mice, each drawn as one image. One judge-free task: list
the peak time of every action potential, in ms on the plot's time axis. The answer is free response and the reward is
binary (as many times as spikes, each within 3 ms of its spike, or not). Splits are by mouse; the benchmark is the 1,267
test tasks.

The taskset carries no tools: a coding harness plays it in a network-free sandbox that holds the image as a file, with
Pillow and NumPy installed. ``eval patchseq-spike-times`` uses the built-in ``bash`` harness unless told otherwise.
"""

from .taskset import PatchseqSpikeConfig, PatchseqSpikeData, PatchseqSpikeTask, PatchseqSpikeTaskset

__all__ = ["PatchseqSpikeConfig", "PatchseqSpikeData", "PatchseqSpikeTask", "PatchseqSpikeTaskset"]
