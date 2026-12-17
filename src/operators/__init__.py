"""Operator learning: DeepONet and FNO generalists, and the specialist FNO control.

See ``common.py`` for the shared input encoding and the
``MaskSampler`` used to train the "any-mask" generalists, ``deeponet.py`` and ``fno.py`` for
the two architectures, and ``train_operator.py`` for the shared, checkpointed training loop.
"""

from __future__ import annotations
