"""Build the paper simulators in an isolated directory with OpenMP."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
CASE_DIR = {"lake": "lake_problem", "reservoir": "susquehanna"}
SOURCES = {"lake": "lake_v2_fast", "reservoir": "susquehanna_v2_fast"}
ONEAPI = Path(os.getenv("ONEAPI_ROOT", r"C:\Program Files (x86)\Intel\oneAPI"))


def library_path(case):
    stem = SOURCES[case]
    return BUILD / (stem + ".dll" if os.name == "nt" else "lib" + stem + ".so")


def build(case):
    dest = library_path(case)
    source = ROOT / CASE_DIR[case] / (SOURCES[case] + ".f90")
    BUILD.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=BUILD) as scratch:
        work = Path(scratch)
        shutil.copyfile(source, work / source.name)
        if os.name == "nt":
            # Use relative filenames so non-ASCII checkout paths also work.
            setup = ONEAPI / "setvars.bat"
            lines = ["@echo off", "setlocal"]
            if not shutil.which("ifx"):
                if not setup.is_file():
                    raise FileNotFoundError("Open an Intel oneAPI command prompt or set ONEAPI_ROOT.")
                lines += [f'call "{setup}" intel64 vs2022 >nul', "if errorlevel 1 exit /b 1"]
            opt = "/O2" if case == "lake" else "/O3"
            lines += [f"ifx /nologo {opt} /fp:precise /Qopenmp /fpe:0 /libs:static /threads /LD "
                      f"{source.name} /Fe:{dest.name}", "exit /b %errorlevel%"]
            (work / "compile.cmd").write_text("\n".join(lines) + "\n", encoding="mbcs")
            cmd = ["cmd.exe", "/d", "/c", "compile.cmd"]
        else:
            cmd = ["gfortran", "-O2" if case == "lake" else "-O3", "-ffp-contract=off", "-fno-fast-math", "-ffree-line-length-none",
                   "-fopenmp", "-fPIC", "-shared", source.name, "-o", dest.name]
        subprocess.run(cmd, check=True, cwd=work)
        os.replace(work / dest.name, dest)
    print(f"Built {dest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=SOURCES)
    args = parser.parse_args()
    for name in ([args.case] if args.case else SOURCES):
        build(name)
