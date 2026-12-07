"""Cell-to-patient (C2P) reference implementation.

C2P learns transferable drug representations by contrastively aligning molecular
structure with drug-induced cellular transcriptomes, and uses the resulting
drug tokens alongside longitudinal patient states to predict individualized
therapeutic responses and adverse effects for treatments unseen during clinical
model training.
"""

__version__ = "0.1.0"

from . import data, evaluation, models, training, utils  # noqa: F401

__all__ = ["data", "evaluation", "models", "training", "utils", "__version__"]
