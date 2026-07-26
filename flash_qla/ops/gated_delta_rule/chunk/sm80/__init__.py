# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]
#
# SM80 (Ampere) forward-only port. Backward and the intra-card CP path are
# not ported; training and auto_cp stay Hopper-only.

from .fused_fwd import fused_gdr_fwd
from .kkt_solve import kkt_solve


def fused_gdr_bwd(*args, **kwargs):
    raise NotImplementedError("FlashQLA SM80 port is forward/inference only.")


def fused_gdr_h(*args, **kwargs):
    raise NotImplementedError("FlashQLA SM80 port is forward/inference only.")
