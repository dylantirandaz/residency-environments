"""ied-eeg-events: a binary-verifiable EEG reading benchmark and RL environment.

A Verifiers v1 taskset over vEpiSet (Lin et al. 2025, Scientific Data; figshare 28069568 version 2; CC BY 4.0): 212
windows of 60 s of clinical scalp EEG from 40 patients evaluated for epilepsy, each given as an int16 NumPy file
``eeg.npy`` (29 channels at 500 Hz) with ``channels.txt`` and a bipolar plot ``overview.png``. One judge-free task: list
the time of every interictal epileptiform discharge. The key is the source's expert marks, reassessed by two
readers with a third deciding disagreements. The answer is free response and the reward is binary under one of two rules over the same rows: ``tasks``
(the times pair one-to-one with the key within 0.2 s at F1 >= 0.8) or ``strict`` (every mark paired, at most
max(1, k // 4) unpaired times for k marks). Splits are by patient, train and test only; the benchmark is the 106 test tasks.

The taskset carries no tools: a coding harness plays it in a network-free sandbox that holds the three files, with
Pillow and NumPy installed. ``eval ied-eeg-events`` uses the built-in ``bash`` harness unless told otherwise.
"""

from .taskset import IedConfig, IedData, IedTask, IedTaskset

__all__ = ["IedConfig", "IedData", "IedTask", "IedTaskset"]
