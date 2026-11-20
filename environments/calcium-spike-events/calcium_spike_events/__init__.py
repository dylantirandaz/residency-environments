"""calcium-spike-events: a binary-verifiable spike-inference benchmark and RL environment.

A Verifiers v1 taskset over the simultaneous cell-attached recordings and two-photon imaging of DANDI 000168 (GENIE
project, HHMI Janelia; CC BY 4.0): 1,524 windows of 30 s from 80 mouse V1 layer 2/3 neurons of 19 animals expressing
jGCaMP8f, 8m or 8s, each given as a CSV fluorescence trace. One judge-free task: list the onset time of every spike
event, in seconds on the file's time axis. The key is the electrical recording of the same neuron. The answer is free
response and the reward is binary (the times match the key events one-to-one within 50 ms, or not). Splits are by
animal; the benchmark is the 291 test tasks.

The taskset carries no tools: a coding harness plays it in a network-free sandbox that holds the trace as a file, with
Pillow and NumPy installed. ``eval calcium-spike-events`` uses the built-in ``bash`` harness unless told otherwise.
"""

from .taskset import CalciumSpikeConfig, CalciumSpikeData, CalciumSpikeTask, CalciumSpikeTaskset

__all__ = ["CalciumSpikeConfig", "CalciumSpikeData", "CalciumSpikeTask", "CalciumSpikeTaskset"]
