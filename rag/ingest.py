"""CLI: index a folder of Markdown files. Unchanged files are skipped; deleted files are removed.

python -m rag.ingest data/handbook
"""

from __future__ import annotations

import sys
from pathlib import Path

from .config import Settings
from .service import build_service


def main() -> None:
    settings = Settings()
    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else settings.docs_dir
    result = build_service(settings).ingest_directory(directory)
    print(
        f"added {len(result.added)}, updated {len(result.updated)}, unchanged {len(result.unchanged)}, "
        f"removed {len(result.removed)}; {result.chunks} chunks written"
    )


if __name__ == "__main__":
    main()
