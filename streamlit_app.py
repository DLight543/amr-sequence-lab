"""Run the deployment copy with Streamlit from any working directory."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from app.streamlit_app import main


if __name__ == "__main__":
    main()
