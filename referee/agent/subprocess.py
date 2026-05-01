# COMP30024 Artificial Intelligence, Semester 1 2026
# Project Part B: Game Playing Agent

import sys
from contextlib import contextmanager
from importlib import import_module
from importlib.util import find_spec
from traceback import format_exc
from typing import Any

from .resources import CountdownTimer, MemoryWatcher, set_space_line
from .io import AsyncProcessStatus, m_pickle, m_unpickle,\
    _ACK, _REPLY_OK, _REPLY_EXC

_STDOUT_OVERRIDE_MESSAGE = "stdout usage is not allowed in agent (use stderr)"



# Wrapper subprocess entry point
def main():
    in_stream = sys.stdin
    out_stream = sys.stdout

    sys.stdout = sys.stderr
    sys.stdin = sys.__stdin__

    def _s_unpickle(s: str) -> Any:
        return m_unpickle(bytes(s, "ascii"))
    def _s_pickle(o: Any) -> str:
        return m_pickle(o).decode("ascii")

    # --- CHANGED THIS SECTION ---
    # The initial config is in argv[1], not the first line of stdin
    try:
        config_data = sys.argv[1]
        cls_module, cls_name, time_limit, space_limit, res_limit_tolerance, \
            cons_args, cons_kwargs = _s_unpickle(config_data)
    except Exception as e:
        # If unpickling fails, the subprocess exits silently or with an error
        return
    # ----------------------------

    timer = CountdownTimer(time_limit, res_limit_tolerance)
    space = MemoryWatcher(space_limit, res_limit_tolerance)

    def _reply(*args: Any):
        status = AsyncProcessStatus(timer.delta(), timer.total(), space.enabled(), space.curr(), space.peak())
        out_stream.write(_s_pickle((status, *args)))
        out_stream.flush()

    with timer, space:
        set_space_line()
        Cls = getattr(import_module(cls_module), cls_name)
        # Use referee referee() dictionary structure if your agent expects it
        instance = Cls(*cons_args, **cons_kwargs)
    _reply(_REPLY_OK, _ACK)

    while True:
        line = in_stream.readline()
        if not line:
            break
        
        name, args, kwargs = _s_unpickle(line)
        
        with timer, space:
            # Your human_agent.action() uses sys.stdin (keyboard)
            # While the loop uses in_stream (referee)
            result = getattr(instance, name)(*args, **kwargs)
        
        _reply(_REPLY_OK, result)

# Only run if directly invoked
if __name__ == "__main__" and sys.argv[0].endswith(__file__):
    try:
        main()
    except KeyboardInterrupt:
        exit(0)
