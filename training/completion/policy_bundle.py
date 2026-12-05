"""Build immutable policy comparison bundles, timing bundles, and release selections."""
import argparse
import json
import re
import shutil
from pathlib import Path

from provenance import digest
from search_round import save

SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def validate_name(name, kind="policy name"):
    if not SAFE_NAME_RE.match(name) or name in (".", ".."):
        raise ValueError(f"invalid {kind}: {name!r}")
    return name


def safe_path_within(base_dir, rel_path):
    base = base_dir.resolve()
    target = (base / rel_path).resolve()
    if not target.is_relative_to(base):
        raise ValueError(f"path escapes directory {base}: {rel_path!r}")
    return target


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def timing_bundle(bundle_dir, out, seed=17):
    """Only the deployable seed runs on device; statistical comparisons keep all seeds."""
    spec = read(bundle_dir / "comparison.json")
    suffix = f".{seed}"
    grouped = set(sum(spec.get("means", {}).values(), []))
    selected = {k: p for k, p in spec["policies"].items() if k not in grouped or k.endswith(suffix)}
    (out / "models").mkdir(parents=True, exist_ok=True)
    for policy in selected.values():
        if "model" in policy:
            src = safe_path_within(bundle_dir, policy["model"])
            dest = safe_path_within(out, policy["model"])
            if not dest.exists():
                shutil.copyfile(src, dest)
            if digest(dest) != policy["model_sha256"]:
                raise ValueError("timing model differs")
    save(out / "comparison.json", dict(policies=selected, means={}, comparisons=[]))


def export_release(bundle_dir, policy_key, release_dir, *, final_population="reserved-natrand-1000", variant=None):
    """Export one verified policy from comparison.json into a standalone release directory."""
    spec = read(bundle_dir / "comparison.json")
    if policy_key not in spec["policies"]:
        raise KeyError(f"policy {policy_key!r} not found in {bundle_dir / 'comparison.json'}")
    chosen = dict(spec["policies"][policy_key])
    release_dir.mkdir(parents=True, exist_ok=True)
    if "model" in chosen:
        source = safe_path_within(bundle_dir, chosen["model"])
        checksum = digest(source)
        if checksum != chosen["model_sha256"]:
            raise ValueError(f"bundle model digest mismatch for {policy_key}")
        name = f"completion-{checksum[:12]}.txt"
        dest = release_dir / name
        if dest.exists():
            if digest(dest) != checksum:
                raise ValueError(f"existing release model differs: {dest}")
        else:
            shutil.copyfile(source, dest)
        chosen["model"] = name
        chosen["model_sha256"] = checksum
    if variant:
        chosen["variant"] = variant
    if "cap" in spec and "protection_cap" not in chosen:
        chosen["protection_cap"] = spec["cap"]
    if final_population:
        chosen["final_population"] = final_population
    save(release_dir / "selection.json", chosen)
    return chosen


def bundle(linear_path, cap, choices, legacy, out, *, full_models=None, timing_out=None, deploy_seed=17):
    linear = read(linear_path)
    methods = linear["limits"][str(cap)]
    out.mkdir(parents=True, exist_ok=False)
    weights = out / "models"
    weights.mkdir()
    policies = {}
    means = {}
    checks = {}

    def put_model(key, path, spec):
        validate_name(key, "policy key")
        checksum = digest(path)
        local = safe_path_within(weights, key + ".txt")
        shutil.copyfile(path, local)
        if digest(local) != checksum:
            raise ValueError("different weights after export")
        policies[key] = dict(spec, model="models/" + local.name, model_sha256=checksum)

    for k in ("B", "B+"):
        cfg = methods[k]
        policies[k] = dict(method=k, rule=cfg["rule"], bias=0, reserve=cfg["reserve"], minimum=3)
        if k == "B+":
            policies[k]["weights"] = cfg["weights"]
    policies["A"] = dict(method="A", rule=methods["B"]["rule"], bias=0, reserve=False, minimum=3)
    if legacy:
        cfg = read(legacy)
        path = safe_path_within(legacy.parent, cfg["model"])
        if digest(path) != cfg["model_sha256"]:
            raise ValueError("invalid legacy model")
        put_model("oldD1", path, {k: cfg[k] for k in ("method", "rule", "bias", "reserve", "minimum")})
    for name, choice in choices.items():
        validate_name(name, "choice method name")
        result = read(choice)
        if result["cap"] != cap:
            raise ValueError("cap differs from selected development operating point")
        selected = result["selected"]
        seeds = result["seeds"]
        point = selected["points"][str(cap)]["mean"]
        members = []
        for seed, trial_root in zip(seeds, selected["models"], strict=True):
            trial = Path(trial_root)
            spec = read(trial / "spec.json")
            fit = read(trial / "fit" / "fit.json")
            if spec["seed"] != seed:
                raise ValueError("unexpected seed")
            key = f"{name}.{seed}"
            path = trial / "fit" / "model.txt"
            trees = fit["trees"]
            if full_models:
                full = full_models / key
                final = read(full / "fit.json")
                expected_spec = dict(fit.get("spec", spec), trees=fit["trees"])
                if (
                    not final.get("full")
                    or final.get("trees") != fit["trees"]
                    or final.get("features") != fit["features"]
                    or final.get("spec") != expected_spec
                    or final["spec"].get("seed") != seed
                ):
                    raise ValueError("final fit changed the frozen configuration")
                path = full / "model.txt"
                trees = final["trees"]
            cfg = dict(
                rule=linear["anchor"]["rule"],
                minimum=3,
                bias=point["bias"],
                reserve=point["reserve"],
                method="D1" if "previous_rank" in fit["features"] else "D0",
                features=fit["features"],
                trees=trees,
            )
            put_model(key, path, cfg)
            members.append(key)
        means[name] = members
        checks[name] = digest(choice)
    comparisons = [[new, old] for new in means for old in ("B", "B+", "oldD1") if old in policies]
    if "stateless" in means and "stateful" in means:
        comparisons.append(["stateful", "stateless"])
    if "light" in means:
        comparisons.extend([[m, "light"] for m in ("stateless", "stateful") if m in means])
    comparisons.append(["B+", "B"])
    if legacy:
        comparisons.extend([["B+", "oldD1"], ["B", "oldD1"]])
    deploy_key = f"new.{deploy_seed}"
    if deploy_key in policies:
        comparisons.extend([[deploy_key, m] for m in ("B", "B+", "oldD1") if m in policies])
    save(
        out / "comparison.json",
        dict(
            cap=cap,
            linear_sha256=digest(linear_path),
            choices=checks,
            policies=policies,
            means=means,
            comparisons=comparisons,
        ),
    )
    if timing_out:
        timing_bundle(out, timing_out, seed=deploy_seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--linear", type=Path, required=True)
    p.add_argument("--cap", type=float, default=0.001)
    p.add_argument("--choice", nargs=2, action="append", metavar=("METHOD", "SELECTION"), required=True)
    p.add_argument("--legacy", type=Path, help="optional reference selection.json to include as oldD1")
    p.add_argument("--full-models", type=Path, help="directory containing <METHOD>.<SEED>/model.txt full-data fits")
    p.add_argument("--timing-out", type=Path, help="optional directory for single-seed latency timing bundle")
    p.add_argument("--export-release", type=Path, help="optional directory to write standalone selection.json and model")
    p.add_argument("--deploy-policy", default="new.17", help="policy key to export when --export-release is set")
    p.add_argument("--deploy-seed", type=int, default=17)
    p.add_argument("--variant", help="optional variant label to record in exported selection.json")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    bundle(
        a.linear,
        a.cap,
        {k: Path(v) for k, v in a.choice},
        a.legacy,
        a.out,
        full_models=a.full_models,
        timing_out=a.timing_out,
        deploy_seed=a.deploy_seed,
    )
    if a.export_release:
        export_release(a.out, a.deploy_policy, a.export_release, variant=a.variant)
