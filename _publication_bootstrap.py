"""Load the checked-out release and its configuration as a unit."""
import os
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
source = root / "src"
if str(source) not in sys.path:
    sys.path.insert(0, str(source))
os.environ["PYTHONPATH"] = str(source)
sys.dont_write_bytecode = True
