"""Combined V26–V30 study, with a CPU-only short option."""

from v26.run import main

from .study import Experiment

if __name__ == "__main__":
    main(extension=Experiment())
