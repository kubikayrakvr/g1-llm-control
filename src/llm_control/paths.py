"""Where things are. Everything is found relative to the repository, so it can be cloned anywhere.

GROOT_DIR overrides the location of GR00T-WholeBodyControl (default: src/GR00T-WholeBodyControl).
Saved files hold paths relative to the repository: write them with rel(), open them with locate().
"""
import os, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "experiments"
GROOT = pathlib.Path(os.environ.get("GROOT_DIR") or ROOT / "src" / "GR00T-WholeBodyControl")


def rel(path):
    """The path as saved in run files: relative to the repository. A relative `path` is taken from the current folder."""
    return os.path.relpath(os.path.abspath(path), ROOT)


def locate(saved):
    """The file a saved path refers to. An absolute path is returned as it is."""
    return ROOT / saved


def scrub(text):
    """An error text without the folders of this machine."""
    for folder, name in ((ROOT, ""), (GROOT, "GR00T-WholeBodyControl/"), (pathlib.Path.home(), "~/")):
        text = text.replace(f"{folder}/", name)
    return text
