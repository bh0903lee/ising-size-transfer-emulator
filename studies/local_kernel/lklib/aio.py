"""Atomic record I/O (Audit r1 F03): a record is written to a temporary file in the same directory and moved into place
with os.replace, so a reader sees either the previous complete file or the new complete file, never a partial one.
read_json never raises on a missing or damaged record: it returns (None, reason), which callers turn into an explicit
retry state."""
import json
import os
import socket
import uuid
from pathlib import Path


def _tmp(path):
    path = Path(path)
    return path.with_name(f'{path.name}.tmp.{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex[:8]}')


def write_bytes(path, data):
    path = Path(path); tmp = _tmp(path)
    try:
        with open(tmp, 'wb') as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def put_json(path, obj, **kw):
    write_bytes(path, json.dumps(obj, **kw).encode())     # serialisation errors happen before anything is written


def write_text(path, text):
    write_bytes(path, text.encode())


def save_torch(path, obj):
    import torch
    path = Path(path); tmp = _tmp(path)
    try:
        torch.save(obj, tmp); os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def read_json(path, need=()):
    """(object, None) for a complete JSON object containing the keys `need`; else (None, 'missing' | 'corrupt: ...')."""
    path = Path(path)
    if not path.exists():
        return None, 'missing'
    try:
        o = json.loads(path.read_text())
    except (ValueError, OSError) as e:
        return None, f'corrupt: {type(e).__name__}'
    if not isinstance(o, dict) or any(k not in o for k in need):
        return None, 'corrupt: missing keys ' + str([k for k in need if not isinstance(o, dict) or k not in o])
    return o, None
