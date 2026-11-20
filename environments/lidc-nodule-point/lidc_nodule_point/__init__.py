"""lidc-nodule-point: point to the lung nodule that radiologists outlined on one chest CT slice.

A Verifiers v1 taskset over LIDC-IDRI (TCIA, CC BY 3.0). Each task is one axial CT slice in a lung window on which at
least two thoracic radiologists outlined the same nodule of 3 mm or more, and no reader marked anything else. The agent
answers with one point; the reward is 1 if it lies within 30 units (of 1000 across the image) of the mean of the
readers' contour centroids, else 0. Slices a fixed point or the lung-mask centre would pass are left out. Two configs:
``tasks`` (every clean case) and ``hard`` (the cases no cheap pixel detector finds among its top five candidates).

The taskset carries no tools: a coding harness plays it in a network-free sandbox that holds the image as a file, with
Pillow and NumPy installed. ``eval lidc-nodule-point`` uses the built-in ``bash`` harness unless told otherwise.
"""

from .taskset import LidcPointConfig, LidcPointData, LidcPointTask, LidcPointTaskset

__all__ = ["LidcPointConfig", "LidcPointData", "LidcPointTask", "LidcPointTaskset"]
