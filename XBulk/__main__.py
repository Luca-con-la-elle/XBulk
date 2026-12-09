"""Makes "python -m XBulk ..." work like the command "XBulk ..." (see cli.py)."""

from .cli import main

raise SystemExit(main())
