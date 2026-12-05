"""Hash actual feature, model, and input artifacts and record Git provenance."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def repository(root, scope):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args]).decode("utf-8").strip()
    return dict(
        root=git("rev-parse", "--show-toplevel"),
        revision=git("rev-parse", "HEAD"),
        scoped_status=git("status", "--porcelain", "--", *scope),
        scoped_diff=git("diff", "--no-ext-diff", "HEAD", "--", *scope),
    )


def dictionary_files(assets):
    files = [assets / "pos_table.dat", assets / "id.def"]
    for sub in ("system", "sudachi", "neologd", "symbol_lattice"):
        files.extend(sorted((assets / sub).glob("*.dat*")))
    return [f for f in files if f.is_file()]


def frozen_files(frozen):
    files = []
    for name in ("comparison.json", "selection.json", "operating-points.json"):
        p = frozen / name
        if p.is_file():
            files.append(p)
    files.extend(sorted((frozen / "models").glob("*.txt")) if (frozen / "models").is_dir() else [])
    files.extend(sorted(frozen.glob("completion-*.txt")))
    return files


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pack", "connection", "binary", "frozen", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--assets", type=Path, help="dictionary assets directory (defaults to --phone/app/src/main/assets)")
    p.add_argument("--phone", type=Path, help="optional Android IME repository root")
    p.add_argument("--converter-jar", type=Path, help="optional compiled Kotlin converter jar")
    p.add_argument("--reader", type=Path, help="optional external reading-teacher repository root")
    p.add_argument("--server", type=Path, help="optional reading-teacher server manifest or binary")
    p.add_argument("--receipt", type=Path, nargs="+", default=[])
    a = p.parse_args()

    assets = a.assets or (a.phone / "app/src/main/assets" if a.phone else None)
    if assets is None:
        p.error("either --assets or --phone must be provided")

    root = Path(__file__).resolve().parents[2]
    dictionaries = dictionary_files(assets)
    pack_manifest = a.pack / "SHA256SUMS.txt"
    pack_hash = {}
    if pack_manifest.is_file():
        for line in pack_manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            expected, member = line.split(maxsplit=1)
            actual = digest(a.pack / member)
            if actual != expected:
                raise ValueError(f"pack hash mismatch for {member}")
            pack_hash[member] = actual

    training_scope = [
        "cmd/jasmine-conversion",
        "runtime/completion",
        "training/completion",
        "training/scripts/kkc_nat_sentences.py",
        "training/scripts/kkc_natreg_sentences.py",
        "training/scripts/jasmine_conversion_sources.py",
        "scripts/phone-suggest.ps1",
    ]
    repos = dict(ranking=repository(root, training_scope))
    files = [
        a.binary,
        a.connection,
        a.connection.with_suffix(".json"),
        *frozen_files(a.frozen),
        *dictionaries,
        *a.receipt,
    ]
    if pack_manifest.is_file():
        files.append(pack_manifest)
    if a.server:
        files.append(a.server)

    kotlin = []
    if a.converter_jar:
        files.append(a.converter_jar)
        src = a.converter_jar.with_suffix(".jar.sources.json")
        if src.is_file():
            files.append(src)
            kotlin = [Path(r["Path"]) for r in json.loads(src.read_text(encoding="utf-8-sig"))]
            files.extend(kotlin)
    if a.phone:
        phone_scope = [str(x.relative_to(a.phone)) for x in kotlin + dictionaries if x.is_relative_to(a.phone)]
        repos["phone"] = repository(a.phone, phone_scope)
    if a.reader:
        reader_scope = ["tools/full-sft/evaluate_llamacpp.py", "tools/full-sft/evaluation_common.py", "tools/asr-reading"]
        repos["teacher"] = repository(a.reader, reader_scope)

    unique_files = list(dict.fromkeys(f.resolve() for f in files))
    metadata = dict(
        repositories=repos,
        pack=pack_hash,
        sha256={str(f): digest(f) for f in unique_files},
    )
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"verified {len(pack_hash)} pack members, {len(metadata['sha256'])} input files")


if __name__ == "__main__":
    main()
