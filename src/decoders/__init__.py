"""Shallow decoders and deep ensembles.

Public surface:

* :class:`~src.decoders.shallow_decoder.ShallowDecoderNet` -- the raw MLP.
* :class:`~src.decoders.shallow_decoder.ShallowDecoder` -- the ``Reconstructor``.
* :class:`~src.decoders.ensemble.DeepEnsemble` -- ten-member deep ensemble of the above.
* :func:`~src.decoders.train_utils.train_mlp` -- the shared, checkpointed training loop.
"""

from __future__ import annotations

from src.decoders.shallow_decoder import ShallowDecoder, ShallowDecoderNet
from src.decoders.ensemble import DeepEnsemble
from src.decoders.train_utils import train_mlp

__all__ = ["ShallowDecoder", "ShallowDecoderNet", "DeepEnsemble", "train_mlp"]
