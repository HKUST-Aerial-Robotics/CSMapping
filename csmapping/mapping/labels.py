"""Semantic map class IDs.

Adapted from VectorMapMerge (80897e6).
"""


CLASS_LABELS = {"background": -1, "ped_crossing": 1, "divider": 2, "boundary": 3}
Name2Label = CLASS_LABELS
Label2Name = {label: name for name, label in CLASS_LABELS.items()}
CLASSES = tuple(label for label in CLASS_LABELS if label != "background")
