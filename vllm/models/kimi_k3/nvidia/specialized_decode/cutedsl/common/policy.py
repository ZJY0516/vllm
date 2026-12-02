# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-batch policy tables."""

import os


def low_latency(name, on="1", off="0"):
    """The value of the lever variable `name`: as set, else `on` with
    VLLM_KIMI_K3_LOW_LATENCY_DECODE (TP8 x DCP8 decode of a few requests per
    engine), else `off`."""
    import vllm.envs as envs

    return os.environ.get(name, on if envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE else off)


def _remap_rows():
    """VLLM_KIMI_K3_VERIFY_ROWS=<q> (K31_S30K overrides it; verify rows per request,
    e.g. 6 for k = 5, 7 for k = 6): the rows of q-token verify batches up to 64 that
    no k = 4 batch has (multiples of q, not of 5). Every batch table gives such a row
    the entry of the nearest multiple of 5 (its k = 4 neighbour), or none when that
    row has none. Rows that are multiples of 5 keep their entries. Default off (no
    remapped rows)."""
    try:
        import vllm.envs as envs

        q = int(os.environ.get("K31_S30K") or envs.VLLM_KIMI_K3_VERIFY_ROWS or 0)
    except ValueError:
        return ()
    if q <= 1 or q == 5:
        return ()
    return tuple(r for r in range(q, 65, q) if r % 5)


REMAP_ROWS = _remap_rows()

# K31_W112=1: TP8 verify steps of 65 to W112_ROWS rows run the whole specialized step
# (o-projection with its all-reduce and AttnRes, MoE front, the wide experts engine
# publishing into the MoE tail, the shared expert, the tail) instead of the wide step.
# STEP_CAP: the rows of the step-sized mailboxes and scratch (the most rows such a step
# takes); every kernel that indexes them is compiled for it. Default off: STEP_CAP 64,
# every table and buffer as before.
W112 = os.environ.get("K31_W112") == "1"
W112_ROWS = 112
STEP_CAP = W112_ROWS if W112 else 64


def batch_table(spec):
    """Per-batch table of integers ("1-2:96,3-8:120"), tuples ("16:64.16.4.8") or names
    ("16-64:trtllm"); later entries override earlier ones."""
    table = {}
    for item in filter(None, spec.split(",")):
        span, value = item.split(":")
        lo, _, hi = span.partition("-")
        if "." in value:
            value = tuple(map(int, value.split(".")))
        elif value.lstrip("-").isdigit():
            value = int(value)
        table.update({b: value for b in range(int(lo), int(hi or lo) + 1)})
    for row in REMAP_ROWS:
        near = 5 * ((row + 2) // 5)
        if near in table:
            table[row] = table[near]
        else:
            table.pop(row, None)
    return table
