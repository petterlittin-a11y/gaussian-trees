"""Build a clean PDF and a TeX source archive from the manuscript directory.

Usage: python tools/build_paper.py
Needs pdfLaTeX with the packages used in paper/main.tex. The distributed
bibliography is already built. Use --bibtex to regenerate it from the .bib.
"""

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "paper"
OUTPUT = ROOT / "build"


def sources():
    main = (SOURCE / "main.tex").read_text(encoding="utf-8")
    included = re.findall(r"\\input\{([a-z]+)\}", main)
    names = ["main.tex", "main.bbl", "references.bib"]
    names.extend(f"{stem}.tex" for stem in included)
    combined = "\n".join(
        (SOURCE / name).read_text(encoding="utf-8")
        for name in names
        if name.endswith(".tex")
    )
    names.extend(
        re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([a-z_]+\.pdf)\}", combined)
    )
    names.extend(
        f"anc/{n}" for n in ("README.txt", "bounds.py", "layout.py", "reproduce.py")
    )
    tables = (
        "concurrency devices forecast frontier layouts offers packs prices ranks "
        "recordings replay rounds simulator transfer widths"
    )
    names.extend("anc/" + n + ".csv" for n in tables.split())
    for name in names:
        if not (SOURCE / name).is_file():
            raise FileNotFoundError(name)
    return sorted(set(names), key=lambda n: (n != "main.tex", n.startswith("anc/"), n))


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def build(bibtex=False):
    OUTPUT.mkdir(exist_ok=True)
    env = dict(
        os.environ,
        SOURCE_DATE_EPOCH="1797724800",
        FORCE_SOURCE_DATE="1",
        TZ="UTC",
        max_print_line="2000",
    )
    files = sources()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name in files:
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SOURCE / name, path)

        def run(*args):
            proc = subprocess.run(
                args,
                cwd=folder,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
            )
            if proc.returncode:
                print(proc.stdout.decode("utf-8", errors="replace")[-4000:])
                proc.check_returncode()

        for i in range(3):
            run(
                "pdflatex",
                "-interaction=nonstopmode",
                "-halt-on-error",
                "-no-shell-escape",
                "-file-line-error",
                "main.tex",
            )
            if i == 0 and bibtex:
                run("bibtex", "main")
        log = (folder / "main.log").read_text(encoding="utf-8", errors="replace")
        errors = [
            s
            for s in log.splitlines()
            if re.search(
                r"undefined references|undefined citations|multiply defined|"
                r"Missing character|Rerun to get cross-references right",
                s,
                re.IGNORECASE,
            )
        ]
        if errors:
            raise RuntimeError("\n".join(errors))
        print(next(s for s in log.splitlines() if "Output written on" in s))
        pdf = OUTPUT / "Gaussian-Trees.pdf"
        shutil.copyfile(folder / "main.pdf", pdf)
        source_zip = OUTPUT / "Gaussian-Trees-source.zip"
        with zipfile.ZipFile(source_zip, "w") as package:
            for name in files:
                info = zipfile.ZipInfo(name, date_time=(2026, 12, 20, 0, 0, 0))
                info.external_attr = 0o100644 << 16
                info.create_system = 3
                package.writestr(
                    info,
                    (folder / name).read_bytes(),
                    compress_type=zipfile.ZIP_DEFLATED,
                    compresslevel=9,
                )
    for file in (pdf, source_zip):
        print(digest(file), file.name)
    if digest(pdf) == digest(ROOT / pdf.name):
        print("PDF matches the archived copy byte for byte.")
    else:
        print(
            "Different PDF bytes. Check TeX versions, fonts, metadata and pagination."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bibtex", action="store_true", help="regenerate bibliography")
    build(parser.parse_args().bibtex)
