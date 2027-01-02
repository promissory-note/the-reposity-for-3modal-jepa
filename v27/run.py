"""Run V27 and its V26 references in the same pass."""

from v26.run import main

from . import study

if __name__ == "__main__":
    main(extension=study)
