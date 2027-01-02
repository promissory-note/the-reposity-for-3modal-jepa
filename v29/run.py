"""Shared-coordinate and fit-budget probes with all V26-V28 controls."""

from v26.run import main

from .study import Experiment

if __name__ == "__main__":
    main(extension=Experiment())
