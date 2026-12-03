"""Runtime modules, with compatibility lookup for historical research commands.

The application imports its dependencies from this directory. Older experiment
commands such as ``python -m src.campaign7_run`` continue to find their modules
in the sibling research directory without leaving duplicate files in src.
"""
from pathlib import Path

_research_directory = Path(__file__).resolve().parents[1] / 'research'
if _research_directory.is_dir():
    __path__.append(str(_research_directory))
