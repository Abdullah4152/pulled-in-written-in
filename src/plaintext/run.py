"""Start one work stream: the scheduler of emw/run.py with the units of plaintext/units.py added.

    PYTHONPATH=src python -m plaintext.run --plan src/plan_plain_text.json --stream 0
"""
import sys

from emw import run as R

from . import units

R.KINDS.update(units.KINDS)

if __name__ == "__main__":
    sys.exit(R.main())
