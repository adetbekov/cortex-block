"""Ablation of step 1 (docs/onepagers/step1.md): 1c (models/ladder_free.py) with the ladder collapsed to a single level.
Same encoder and essence z_T; every layer below z_T is deterministic, so one essence gives exactly one image."""

from functools import partial

from models.baseline import load
from models.ladder_free import Ladder

seed0, seed1, seed2 = (partial(load, Ladder, "ladder_flat", s) for s in range(3))  # release step1-v1
local0, local1, local2 = (partial(load, Ladder, "ladder_flat", s, local=True) for s in range(3))  # your own run
