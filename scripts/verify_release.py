"""Release verification script (v1.0.0): strict schema/golden verify, self-inclusive source + wheel leak scan."""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from poolstudy.cli import run_demo, run_verify  # noqa: E402


def _leak_pattern() -> re.Pattern[str]:
    parts = [
        "GCLH" + "_",
        "TCGA" + r"-[A-Z0-9]{2}-[A-Z0-9]{4}",
        "DG" + r"_\d+",
        r"P\d{4}_[A-F0-9]{8}",
        r"[A-Z]:\\My" + "Demo",
        r"[A-Z]:\\Load" + "_Data",
        "d49" + "_grid",
    ]
    return re.compile("|".join(parts))


def main() -> None:
    checks = run_verify()
    print("Verify checks:", json.dumps(checks, indent=2))
    assert all(checks.values()), f"Failed checks: {checks}"

    demo = run_demo()
    print("4-arm synthetic demo J_HU:", f"{demo['J_HU_demo']:.6f}", "| MSD closure:", demo["msd_closure_err"])

    pat = _leak_pattern()
    leaks = []
    for p in ROOT.rglob("*"):
        if (
            p.is_file()
            and p.suffix in {".py", ".md", ".csv", ".json", ".yaml", ".yml", ".toml", ".cff"}
            and "__pycache__" not in p.parts
            and ".pytest_cache" not in p.parts
            and "build" not in p.parts
        ):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            hits = pat.findall(txt)
            if hits:
                leaks.append((str(p.relative_to(ROOT)), sorted(set(hits))))
    print(f"Source privacy/path leaks (self-inclusive): {len(leaks)}")
    if leaks:
        raise SystemExit(f"Source leaks: {leaks}")

    # Build and scan wheel inside a disposable temp directory
    tmp = Path(tempfile.mkdtemp(prefix="poolstudy_whl_scan_"))
    try:
        import setuptools.build_meta as bm
        prev_cwd = Path.cwd()
        shutil.copytree(ROOT, tmp / "buildsrc", ignore=shutil.ignore_patterns(".git", "build", "*.egg-info", "__pycache__", ".pytest_cache"))
        os.chdir(tmp / "buildsrc")
        try:
            whl_name = bm.build_wheel(str(tmp))
        finally:
            os.chdir(prev_cwd)
        whl_leaks = []
        with zipfile.ZipFile(tmp / whl_name) as z:
            for name in z.namelist():
                if name.endswith((".py", ".csv", ".json", ".md", ".txt")):
                    hits = pat.findall(z.read(name).decode("utf-8", errors="ignore"))
                    if hits:
                        whl_leaks.append((name, sorted(set(hits))))
        print(f"Wheel ({whl_name}) privacy/path leaks: {len(whl_leaks)}")
        if whl_leaks:
            raise SystemExit(f"Wheel leaks: {whl_leaks}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

if __name__ == "__main__":
    main()
