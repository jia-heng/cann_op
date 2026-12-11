"""Which TLA synchronization model the installed triton-ascend uses.

Up to triton-ascend ``f1997518`` (2026-11-18) the compiler always injected intra-core
synchronization, so a kernel could hand-write just its hot-path ``tla.sync.set_flag`` /
``wait_flag`` pairs and let the compiler cover the rest.  Commit ``531e954c8``
("[TLA](feat) Infer sync options", 2026-11-19) added
``triton.language.extra.tla._options.infer_sync_options``, which passes
``--disable-hivm-auto-inject-sync=true`` as soon as a kernel contains **any** handwritten
intra-core flag, and rejects mixing the two models outright::

    if manual_intra and intra is False:
        raise ValueError("TLA cannot combine handwritten and automatic intra-core
                          synchronization")

On such a build a kernel that hand-writes only part of its intra-core dependencies
deadlocks the core (``aicore timeout``) instead of running slowly, so the handwritten
kernels here must not be launched at all.  ``tla.pipeline`` is the replacement: it owns
synchronization and buffer rotation.
"""


def _probe():
    try:
        from triton.language.extra.tla import _options
    except Exception:
        return False
    return hasattr(_options, "infer_sync_options")


#: True when the build auto-disables intra-core sync for any handwritten flag, i.e. when
#: partial handwritten intra-core synchronization deadlocks instead of working.
AUTO_INTRA_SYNC_OPT_OUT = _probe()

#: True when handwritten intra-core ``tla.sync`` flags are still safe to launch.
HANDWRITTEN_INTRA_SYNC_OK = not AUTO_INTRA_SYNC_OPT_OUT

_CUBE_CORES = None


def cube_cores():
    """Cube-core count, queried once: it is the hard ceiling on a @tla.jit grid.

    A ``@tla.jit`` mix kernel is launched with ``block_dim`` clamped to
    ``cube_core_num`` (``launcher.py`` sets ``physical_blocks`` from it and
    ``launcher_args.h`` takes ``min(logicalBlocks, physical_blocks)`` whenever
    AutoBlockify is on, which is now the fixed backend policy), but the AutoBlockify
    block loop is not generated for TLA kernels -- a plain ``@triton.jit`` kernel covers
    a grid of 40 on a 28-core part while a TLA one silently runs only blocks 0..27.  So
    TLA kernels must keep the grid within the core count and walk their remaining
    logical programs themselves.
    """
    global _CUBE_CORES
    if _CUBE_CORES is None:
        import torch
        import torch_npu
        _CUBE_CORES = int(
            torch_npu.npu.get_device_properties(torch.npu.current_device()).cube_core_num)
    return _CUBE_CORES


def split_programs(nprog):
    """Factor ``nprog`` logical programs into ``(grid, jobs)`` with ``grid <= cores``.

    ``jobs`` is the number of logical programs each block walks.  Returns
    ``(None, None)`` when no exact factorisation fits, so a caller falls back to another
    implementation rather than silently skipping programs.  Note that an exact split
    costs nothing here: with ``nprog`` just above the core count the wall time is already
    two rounds of work for the busiest core, which is what ``jobs == 2`` also costs.
    """
    cores = cube_cores()
    if nprog <= cores:
        return nprog, 1
    for jobs in range(-(-nprog // cores), nprog + 1):
        if nprog % jobs == 0 and nprog // jobs <= cores:
            return nprog // jobs, jobs
    return None, None
