"""Build a portable Job 044 source archive including working-tree code and the locked environment."""
import argparse
import hashlib
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def build(target):
    members = {ROOT / name for name in ("pyproject.toml", "uv.lock", "README.md", "AGENTS.md")}
    # The release hash includes all top-level framework and baseline Python files.
    for directory in ("framework", "baselines", "benchmarks", "src"):
        members.update((ROOT / directory).rglob("*.py"))
    for name in ("rollback_frames.py", "rollback_progressive.py", "rollback_rescue.py"):
        members.add(ROOT / "jobs/037_polar_tractable" / name)
    for name in ("paper_curve.py", "paper_curve_analysis.py", "paper_quadrature.py"):
        members.add(ROOT / "jobs/039_polar_paper" / name)
    members.update(HERE.glob("*.py"))
    members.update(HERE.glob("*.sh"))
    members.update(HERE.glob("*.md"))
    if HERE / "analyze.py" not in members:
        raise ValueError("Job 044 analysis is missing")
    for path in members:
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing or nonregular source: {path}")
    with tarfile.open(target, "x:gz") as archive:
        for path in sorted(members):
            archive.add(path, arcname=path.relative_to(ROOT), recursive=False)
    print(f"{hashlib.sha256(target.read_bytes()).hexdigest()}  {target} ({len(members)} source files, {target.stat().st_size} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="New .tar.gz file; an existing archive is preserved")
    build(parser.parse_args().archive)
