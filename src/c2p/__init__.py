"""Cell-to-patient (C2P) reference implementation.

C2P embeds compounds and their targets in a shared perturbation representation
by jointly aligning molecular features and cellular perturbation profiles, then
uses the resulting compound and target tokens alongside longitudinal patient
states to predict population-level and individualized therapeutic outcomes for
perturbagens without clinical data of their own.
"""

__version__ = "0.2.0"

from . import data, evaluation, models, training, utils  # noqa: F401

__all__ = ["data", "evaluation", "models", "training", "utils", "__version__"]
