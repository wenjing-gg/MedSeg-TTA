"""Build shareable metadata without modifying inputs used for computation."""

import os
import re
import traceback
from collections.abc import Mapping

REDACTED = "[redacted]"
_PRIVATE_KEY = re.compile(
    r"(?:^|_)(?:path|paths|dir|dirs|dirname|directory|root|folder|subfolder|file|"
    r"filename|checkpoint|ckpt|password|passwd|secret|token|key|credential|"
    r"credentials|username|hostname|url|uri)(?:_|$)"
)
_PRIVATE_OPTIONS = {
    "data",
    "source",
    "target",
    "out",
    "output",
    "reference",
    "weights",
    "pretrained_model",
    "resume",
    "logdir",
    "dataroot",
    "user",
    "host",
}
_FILE = re.compile(
    r"\.(?:pt|pth|ckpt|safetensors|onnx|nii|mha|dcm)(?:\.tar|\.gz)?$", re.IGNORECASE
)


def _public_value(value):
    if isinstance(value, os.PathLike):
        return REDACTED
    if isinstance(value, Mapping):
        return public_options(value)
    if isinstance(value, (list, tuple)):
        return [_public_value(item) for item in value]
    if isinstance(value, str):
        if "/" in value or "\\" in value or _FILE.search(value):
            return REDACTED
        return value
    if value is None or isinstance(value, (int, float, bool)):
        return value
    # Arbitrary objects can expose internal filenames through repr() or str().
    return REDACTED


def public_options(options):
    """Return a JSON-ready copy of an argument mapping for logs and checkpoints."""
    result = {}
    for name, value in options.items():
        if not isinstance(name, str) or _public_value(name) == REDACTED:
            continue
        key = name.lower().replace("-", "_")
        if value is not None and (_PRIVATE_KEY.search(key) or key in _PRIVATE_OPTIONS):
            result[name] = REDACTED
        else:
            result[name] = _public_value(value)
    return result


def public_traceback(error):
    """Keep function names and line numbers without paths, source or error text."""
    if error.__traceback__ is None:
        return type(error).__name__
    frames = traceback.walk_tb(error.__traceback__)
    return "\n".join(
        [type(error).__name__]
        + [f"  {frame.f_code.co_name} (line {line})" for frame, line in frames]
    )
