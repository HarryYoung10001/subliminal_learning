"""Dispatch offline measurements, isolated from controller imports."""

import faulthandler
from importlib import import_module


def evaluate(group, cmd, *args):
    if group == "german":
        from . import german

        return {"teachers": german.paired, "paired": german.measure, "decode": lambda: german.decode()}[cmd](*args)
    if group == "owl":
        from . import prediction

        return getattr(prediction, cmd)(*args)
    from . import probes

    if cmd == "forward" and args[0] == "german":
        # behavior() imports strip_think lazily. That module arms a recurring
        # 600 s traceback dump which can segfault long generation workers.
        import_module("hl.train.train")
        faulthandler.cancel_dump_traceback_later()
    return getattr(probes, cmd)(group, *args)
