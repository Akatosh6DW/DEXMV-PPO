"""Bind the preregistration and executable Python sources before new S19 experiments."""
from hashlib import sha256
from pathlib import Path

from run_s19_pose_matrix import freeze


def freeze_sources(output, names):
    scripts = Path(__file__).resolve().parent
    project = scripts.parent
    protocol = project/'docs/experiments/S19/新机四项预注册_20261206.md'
    files = [protocol, Path(__file__), *(scripts/name for name in names)]
    digest = {str(path.relative_to(project)): sha256(path.read_bytes()).hexdigest() for path in files}
    freeze(output/'execution_sources.json', digest)
