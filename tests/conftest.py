import sys
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'
sys.path.insert(0, str(EXAMPLES))

import make_examples  # noqa: E402

if not all((EXAMPLES / name).exists() for name in make_examples.PLATES):
    make_examples.main()
