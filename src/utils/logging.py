from __future__ import annotations

import logging as py_logging
import sys
from datetime import datetime
from pathlib import Path
from typing import TextIO


class Tee:
    def __init__(self, *streams: TextIO) -> None:
        self.streams = streams

    def write(self, data: str) -> int:
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def setup_script_logging(log_path: str | Path, append: bool = True) -> TextIO:
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    handle = path.open(mode, encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, handle)
    sys.stderr = Tee(sys.__stderr__, handle)
    print("")
    print("=" * 80)
    print(f"Log started: {datetime.now().isoformat(timespec='seconds')}")
    print(f"Log file: {path}")
    print(f"Command: {' '.join(sys.argv)}")
    print("=" * 80)
    return handle


def get_logger(name: str, level: int = py_logging.INFO) -> py_logging.Logger:
    py_logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return py_logging.getLogger(name)
