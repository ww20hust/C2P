"""Data ingestion, holdout construction and toy cohort simulation.

The real analyses use restricted clinical cohorts (CHAI, MMC, pan-cancer) that
are not redistributable; this module documents the exact expected schema and
provides a fully synthetic generator with the same structure so every pipeline
stage is runnable end-to-end without protected data. Nothing here is modelled on
patient records — the simulator only reproduces shapes, masks and holdout
semantics.
"""

from __future__ import annotations

from . import holdouts, organoid_ptc, ptc_bundle, schema, simulation, structure

__all__ = ["holdouts", "organoid_ptc", "ptc_bundle", "schema", "simulation", "structure"]
