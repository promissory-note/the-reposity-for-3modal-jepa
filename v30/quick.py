"""V29quick plus the V30 comparisons, no additional cache reads."""

from v26.run import main

from .study import Quick

if __name__ == "__main__":
    main(extension=Quick())
