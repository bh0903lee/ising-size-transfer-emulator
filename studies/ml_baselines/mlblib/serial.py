"""Serialisation of numerical payloads (Audit R3-03, 2026-10-19). NUMERICAL file: hashed into mlb.TRAIN_CODE and
mlb.ROLL_CODE, because these functions decide the bytes (dtype, layout) in which final arrays, nets and checkpoints are
stored. Kept separate from mlblib.ops (pure IO / identity bookkeeping, not hashed) so that an IO-only edit does not
invalidate hundreds of GPU-hours of rollouts, while any change here does."""
import io

import numpy as np
import torch


def npz_bytes(arrays):
    b = io.BytesIO(); np.savez(b, **arrays); return b.getvalue()


def torch_bytes(obj):
    b = io.BytesIO(); torch.save(obj, b); return b.getvalue()
