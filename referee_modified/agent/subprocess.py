# COMP30024 Artificial Intelligence, Semester 1 2026
# Project Part B: Game Playing Agent

import os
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
    # Detect if this subprocess should allow stdin for user input (human_agent)
    allow_stdin = os.environ.get("ALLOW_AGENT_STDIN", "false").lower() == "true"
    
    if allow_stdin:
        # For human_agent: read method calls from socket, write results to stdout
        # This allows stdin to be inherited for keyboard input
        import socket as socket_module
        
        socket_port = int(os.environ.get("AGENT_SOCKET_PORT", "0"))
        
        # Connect to the referee's socket server
        try:
            sock = socket_module.socket(socket_module.AF_INET, socket_module.SOCK_STREAM)
            sock.connect(('127.0.0.1', socket_port))
            in_stream_file = sock.makefile('r')
        except Exception as e:
            # Fallback if socket connection fails
            in_stream = sys.stdin
            in_stream_file = None
        
        out_stream = sys.stdout
        sys.stdout = sys.stderr
        # sys.stdin stays as original stdin for keyboard input
    else:
        # For other agents: use stdin/stdout as usual
        in_stream = sys.stdin
        in_stream_file = None
        out_stream = sys.stdout
        sys.stdout = sys.stderr
        sys.stdin = sys.__stdin__

    def _s_unpickle(s: str) -> Any:
        return m_unpickle(bytes(s, "ascii"))
    def _s_pickle(o: Any) -> str:
        return m_pickle(o).decode("ascii")

    # The initial config is in argv[1]
    try:
        config_data = sys.argv[1]
        cls_module, cls_name, time_limit, space_limit, res_limit_tolerance, \
            cons_args, cons_kwargs = _s_unpickle(config_data)
    except Exception as e:
        # If unpickling fails, the subprocess exits silently or with an error
        return

    timer = CountdownTimer(time_limit, res_limit_tolerance)
    space = MemoryWatcher(space_limit, res_limit_tolerance)

    def _reply(*args: Any):
        status = AsyncProcessStatus(timer.delta(), timer.total(), space.enabled(), space.curr(), space.peak())
        out_stream.write(_s_pickle((status, *args)))
        out_stream.flush()

    with timer, space:
        set_space_line()
        Cls = getattr(import_module(cls_module), cls_name)
        instance = Cls(*cons_args, **cons_kwargs)
    _reply(_REPLY_OK, _ACK)

    # Determine which stream to read from
    read_stream = in_stream_file if in_stream_file is not None else in_stream
    
    while True:
        line = read_stream.readline()
        if not line:
            break
        
        name, args, kwargs = _s_unpickle(line)
        
        with timer, space:
            result = getattr(instance, name)(*args, **kwargs)
        
        _reply(_REPLY_OK, result)

# Only run if directly invoked
if __name__ == "__main__" and sys.argv[0].endswith(__file__):
    try:
        main()
    except KeyboardInterrupt:
        exit(0)
