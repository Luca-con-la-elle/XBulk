"""python -m XBulk ...: the same as the XBulk command (cli.main)."""
import sys

from .cli import main

sys.exit(main())
