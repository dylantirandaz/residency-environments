"""aariz-cephalometry: mark the 29 Aariz landmarks on a lateral cephalometric radiograph.

A Verifiers v1 taskset over Aariz (Sci Data 2025, CC BY 4.0): 1,000 lateral cephalograms from 7 X-ray units, each
marked by junior and senior orthodontists. Each task is one radiograph; the agent answers with one JSON object giving
the pixel position of all 29 landmarks (15 skeletal, 8 dental, 6 soft tissue). A landmark counts when it lies within its
tolerance (3 to 5 mm) of the key, the mean of the two orthodontist files. The reward is binary. Two configs share the
tasks and splits: ``tasks`` passes at 22 of 29 landmarks, ``strict`` needs all 29. Cases that a blind per-device shape
passes are left out.

The taskset carries no tools: a coding harness plays it in a network-free sandbox that holds the image as a file, with
Pillow and NumPy installed. ``eval aariz-cephalometry`` uses the built-in ``bash`` harness unless told otherwise.
"""

from .taskset import AarizConfig, AarizData, AarizTask, AarizTaskset

__all__ = ["AarizConfig", "AarizData", "AarizTask", "AarizTaskset"]
