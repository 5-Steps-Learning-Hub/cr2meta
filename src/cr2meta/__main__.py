"""Enable `python -m cr2meta` CLI execution without requiring prior wheel installation."""

import sys
from .cli import main

if __name__ == "__main__":
    sys.exit(main())
