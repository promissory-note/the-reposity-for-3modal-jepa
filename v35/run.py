"""Use the V26 driver for V35, including its split checks, atomic stages and output protection."""

import sys

from v26.run import main

from .study import Experiment, Quick

if __name__ == "__main__":
    if sys.argv[1:2] == ["quick"]:
        sys.argv[1] = "cpu"
        main(extension=Quick())
    else:
        main(extension=Experiment())
