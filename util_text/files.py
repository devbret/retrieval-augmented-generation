import os
from typing import List


def yield_files(root: str) -> List[str]:
    for dirpath, _, files in os.walk(root):
        for name in files:
            if name.startswith("."):
                continue
            path = os.path.join(dirpath, name)
            if os.path.getsize(path) == 0:
                continue
            yield path