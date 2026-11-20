"""autopet-lesion-points: mark every malignant FDG-avid lesion on a whole-body PET maximum-intensity projection.

A Verifiers v1 taskset over TCIA FDG-PET-CT-Lesions (defaced release, CC BY 4.0). Each task is one maximum-intensity
projection (MIP) of a whole-body FDG PET scan of a patient with melanoma, lung cancer or lymphoma. The agent answers with
one point per lesion target, where lesions that overlap, touch or lie within about 6 mm of each other in the image form one target. The reward is 1 only if
the points and the targets match one-to-one, none missing and none extra. Views a fixed set of points would pass are left
out. Two configs: ``tasks`` (every clean view) and ``hard`` (the views no cheap pixel detector solves among its top five
settings).

The taskset carries no tools: a coding harness plays it in a network-free sandbox that holds the image as a file, with
Pillow and NumPy installed. ``eval autopet-lesion-points`` uses the built-in ``bash`` harness unless told otherwise.
"""

from .taskset import AutopetConfig, AutopetData, AutopetTask, AutopetTaskset

__all__ = ["AutopetConfig", "AutopetData", "AutopetTask", "AutopetTaskset"]
