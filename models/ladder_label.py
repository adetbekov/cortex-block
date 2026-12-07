"""Variant 1b of step 1 (docs/onepagers/step1.md): the learned ladder of models/ladder_free.py with the essence z_T
tied to a class embedding (prior N(e_y, I)); the label enters nowhere else."""

from functools import partial

from models.baseline import load
from models.ladder_free import Ladder

seed0, seed1, seed2 = (partial(load, Ladder, "ladder_label", s) for s in range(3))  # release step1-v1
local0, local1, local2 = (partial(load, Ladder, "ladder_label", s, local=True) for s in range(3))  # your own run
