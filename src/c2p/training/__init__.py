"""Training loops for contrastive alignment and clinical outcome models."""

from .contrastive import align_drug_representation
from .clinical import train_model_pair

__all__ = ["align_drug_representation", "train_model_pair"]
