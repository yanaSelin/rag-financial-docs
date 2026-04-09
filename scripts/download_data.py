"""Download a subset of FinanceBench PDFs from GitHub for local use."""

import logging
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from domain import INDEXED_DOC_NAMES

logger = logging.getLogger(__name__)

BASE_URL = "https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs"


def download_pdfs(output_dir: str = "data/pdfs") -> None:
    """Download PDF subset from FinanceBench GitHub repo.

    Args:
        output_dir: Local directory to save PDFs.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    for name in INDEXED_DOC_NAMES:
        dest = Path(output_dir) / f"{name}.pdf"
        if dest.exists():
            logger.info("Already exists: %s.pdf", name)
            continue
        url = f"{BASE_URL}/{name}.pdf"
        logger.info("Downloading %s.pdf", name)
        try:
            urllib.request.urlretrieve(url, dest)
        except Exception as exc:
            logger.error("Failed to download %s: %s", name, exc)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    download_pdfs()
