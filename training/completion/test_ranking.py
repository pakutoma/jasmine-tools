import json
import unittest
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from choose_trial import common_point
from evaluate import DocumentOccurrences, Replay
from extended_features import EXTRA, shape
from linear_rule import scores as linear_scores, statistics_terms
from ranking import PrefixFeatures, Rule, reserve_exact
from report import collect, selected_targets
from train import query_weights


def candidate(surface, exact=0, completion=0, reading=None, history=0, history_reading=None):
    return dict(
        surface=surface, exact=exact, completion=completion, reading=reading,
        readings=[reading] if reading else [], exactCost=80 if exact else None,
        cost=50 if completion else None, historyRank=history, historyReading=history_reading,
        context=[0.0] * 6,
    )


def step(text, *pool):
    return dict(input=text, candidates=list(pool), generated_pair=False, capped_pair=False)


class RankingTest(unittest.TestCase):
    def test_operating_point_is_shared_and_meets_all_three_seed_caps(self):
        base = dict(ops100=440.0, top1=0.95, top3=0.98, push=0.0, n=5000, exact_eligible=4900)

        def row(bias, ops, push):
            return dict(bias=bias, reserve=False, word=dict(base, ops100=ops, push=push), multi=base)

        seeds = [dict(grid=[row(0.0, 430.0, x), row(1.0, 433.0, 0.001)]) for x in (0.0005, 0.0005, 0.002)]
        excess, _, chosen = common_point(seeds, dict(word=base, multi=base), base, 0.0015)
        self.assertEqual(excess, 0.0)
        self.assertEqual(chosen["bias"], 1.0)
        self.assertEqual(chosen["word"]["ops100"], 433.0)

    def test_extended_features_use_observed_rivals_and_unicode_codepoints(self):
        a = candidate("東京", exact=1)
        a["baseDecisionMargin"] = 0.75
        b = candidate("駅", exact=2)
        b["exactCost"] = 105
        extra = candidate("𠮷なカＡ", completion=1, reading="とうきょう")
        engine = PrefixFeatures(Rule(), extended=True)
        _, rows = engine.step("", step("とうき", a, b, extra))
        extended = dict(zip(EXTRA, rows[2][23:], strict=True))
        self.assertEqual(shape(extra["surface"]), (4, 0.25, 0.25, 0.25, 0.25))
        self.assertEqual(extended["second_minus_first_exact_cost"], 25)
        self.assertEqual(extended["base_decision_margin"], 0.75)
        self.assertEqual((extended["exact_count"], extended["completion_count"]), (2, 1))
        self.assertTrue(extended["sentence_start"])
        self.assertFalse(extended["has_left"])
        self.assertAlmostEqual(extended["typed_fraction"], 3 / 5)
        base = np.array([0.4, 0.2, -0.3])
        np.testing.assert_array_equal(
            linear_scores(base, statistics_terms(np.array(rows, np.float32)), np.zeros(9)), base
        )

    def test_repeated_commitment_survives_eviction_and_batch_boundary(self):
        occurrences = DocumentOccurrences()
        self.assertEqual(occurrences.flags([("doc:0", "とうきょう", "東京")]), [False])
        different = [("doc:1", "かな", str(i)) for i in range(65)]
        self.assertFalse(any(occurrences.flags(different)))
        self.assertEqual(
            occurrences.flags([
                ("doc:2", "とうきょう", "東京"),
                ("doc:2", "ひがしきょう", "東京"),
                ("other:0", "とうきょう", "東京"),
            ]),
            [True, False, False],
        )

    def test_history_subset_preserves_earlier_unselected_commitments(self):
        def target(sid, reading, surface):
            return dict(
                id=sid, reading=reading, surface=surface, kind="word", left="", in_dict=True,
                seenBefore=False, steps=[step(reading, candidate(surface, exact=1))],
            )

        rows = [target("doc:0", "あ", "亜")]
        rows.extend(target(f"doc:{i}", "あ", str(i)) for i in range(1, 300))
        selected = [target("doc:300", "あ", "亜"), target("doc:301", "い", "亜"), target("other:0", "あ", "亜")]
        with TemporaryDirectory() as tmp:
            pool, ids = Path(tmp) / "pool.jsonl", Path(tmp) / "ids.jsonl"
            pool.write_text("\n".join(json.dumps(t) for t in rows + selected), encoding="utf-8")
            ids.write_text("\n".join(json.dumps({"id": t["id"]}) for t in selected), encoding="utf-8")
            args = SimpleNamespace(input=[pool], include_ids=ids, cohort="word", wait_for_inputs=False, history=True)
            totals = {}
            collect(args, {"B": {"reserve": False}}, Rule(), {}, totals, defaultdict(dict), {}, None)
        self.assertEqual(totals["B/raw/gen3-tap3/repeat"][0], 1)
        self.assertEqual(totals["B/raw/gen3-tap3/first"][0], 2)

    def test_multi_region_contains_two_complete_primary_units(self):
        rows = [
            dict(id="doc:0", kind=k, start=s, end=e)
            for k, s, e in (("word", 0, 4), ("word", 4, 5), ("M1", 1, 5), ("M1", 0, 5), ("M1", 0, 4))
        ]
        self.assertEqual(list(selected_targets(rows, "multi")), [rows[3]])

    def test_trainable_prefixes_share_one_commitment(self):
        self.assertEqual(query_weights([0, 2, 4], 4, 2), [1 / 6, 1 / 6, 1 - 1 / 3])
        self.assertEqual(query_weights([0, 2], 4, 5), [0.5, 0.5])
        self.assertEqual(query_weights([4], 4, 5), [1.0])
        self.assertEqual(query_weights([], 4, 5), [])

    def test_previous_prefix_only_for_contiguous_growth(self):
        f = PrefixFeatures(Rule(), minimum=1)
        c = candidate("時", completion=1, reading="とき")
        f.step("", step("と", c))
        _, rows = f.step("", step("とき", candidate("時", exact=1)))
        self.assertEqual(rows[0][16:20], [1, 0, False, True])
        _, rows = f.step("", step("と", c))
        self.assertTrue(np.isnan(rows[0][16]))
        _, rows = f.step("私", step("とき", candidate("時", exact=1)))
        self.assertTrue(np.isnan(rows[0][16]))
        f.reset()
        _, rows = f.step("私", step("とき", candidate("時", exact=1)))
        self.assertTrue(np.isnan(rows[0][16]))

    def test_redraw_preserves_predecessor_and_refreshes_next_prefix(self):
        f = PrefixFeatures(Rule(), minimum=1)
        f.step("", step("と", candidate("時", completion=1, reading="とき")))
        exact = candidate("時", exact=1)
        frame = step("とき", exact)
        _, first = f.step("", frame)
        _, again = f.step("", frame)
        self.assertEqual(first[0][16:20], again[0][16:20])
        self.assertEqual(again[0][16:20], [1, 0, False, True])
        f.step("", step("とき", exact, candidate("常盤", completion=1, reading="ときわ")))
        _, following = f.step("", step("ときわ", candidate("常盤", exact=1)))
        self.assertTrue(following[0][19])

    def test_history_exact_and_missing_gold(self):
        a, b, c = [candidate(s, completion=i, reading="あい") for i, s in enumerate(("甲", "乙", "丙"), 1)]
        hist = candidate("亜", history=2, history_reading="あ")
        exact = candidate("阿", exact=1)
        pool = [a, b, c, hist, exact]
        self.assertEqual(reserve_exact([0, 1, 3, 2, 4], pool, 1), [0, 1, 3, 2, 4])
        self.assertEqual(reserve_exact([0, 1, 2, 3, 4], pool, 1), [0, 1, 4, 2, 3])
        self.assertEqual(reserve_exact([0, 1, 2, 3], pool[:4], 1), [0, 1, 3, 2])
        targets = [
            dict(id="doc:0", kind="word", left="", reading="あ", surface=ref, in_dict=False, steps=[step("あ", *pool)])
            for ref in ("阿", "無")
        ]
        d = Replay(targets, minimum=1)
        raw, post, need = d.orders(np.tile(np.array([5.0, 4.0, 3.0, 2.0, 1.0]), 2))
        self.assertEqual(list(need), [True, True])
        self.assertEqual(list(raw), [5, np.inf])
        self.assertEqual(list(post), [3, np.inf])
        self.assertEqual(d.metrics(post)["n"], 2)

    def test_no_source_candidate_stays_in_denominator(self):
        d = Replay([dict(id="doc:0", kind="word", left="", reading="あ", surface="亜", in_dict=False, steps=[step("あ")])])
        raw, post, need = d.orders(np.empty(0))
        self.assertFalse(need[0])
        self.assertEqual(float(raw[0]), np.inf)
        self.assertEqual(d.metrics(post)["ops100"], 400.0)

    def test_policy_bundle_timing_and_release_export(self):
        from policy_bundle import bundle, export_release
        from provenance import digest, frozen_files

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rule = dict(
                insertion=1.0, source_rank=0.5, input_bonus=0.25, length_cost=0.5,
                logarithmic=False, history_insertion=0.0, history_recency=0.25, history_length=0.5,
            )
            linear_path = root / "linear.json"
            linear_path.write_text(json.dumps(dict(
                anchor=dict(rule=rule, reserve=False),
                limits={"0.001": {
                    "B": dict(rule=rule, reserve=False),
                    "B+": dict(rule=rule, reserve=False, weights=[0.0] * 9),
                }},
            )), encoding="utf-8")

            model_paths = []
            full_dir = root / "full"
            for seed in (17, 37):
                tdir = root / f"trial-s{seed}"
                (tdir / "fit").mkdir(parents=True)
                trial_spec = dict(seed=seed, trees=240, objective="lambdarank")
                (tdir / "spec.json").write_text(json.dumps(trial_spec), encoding="utf-8")
                (tdir / "fit" / "model.txt").write_text(f"dev-model-{seed}\n", encoding="utf-8")
                (tdir / "fit" / "fit.json").write_text(json.dumps(dict(
                    spec=trial_spec, full=False, trees=200, features=["exact_rank", "is_exact"],
                )), encoding="utf-8")
                model_paths.append(str(tdir))

                fdir = full_dir / f"new.{seed}"
                fdir.mkdir(parents=True)
                (fdir / "model.txt").write_text(f"full-model-{seed}\n", encoding="utf-8")
                (fdir / "fit.json").write_text(json.dumps(dict(
                    spec=dict(trial_spec, trees=200), full=True, trees=200, features=["exact_rank", "is_exact"],
                )), encoding="utf-8")

            choice_path = root / "choice.json"
            choice_path.write_text(json.dumps(dict(
                cap=0.001,
                seeds=[17, 37],
                selected=dict(
                    models=model_paths,
                    points={"0.001": dict(mean=dict(bias=0.625, reserve=False))},
                ),
            )), encoding="utf-8")

            with self.assertRaises(ValueError):
                bundle(linear_path, 0.001, {"../escape": choice_path}, None, root / "bad-name")

            bad_full = root / "bad-full"
            bad_f17 = bad_full / "new.17"
            bad_f17.mkdir(parents=True)
            (bad_f17 / "model.txt").write_text("swapped\n", encoding="utf-8")
            (bad_f17 / "fit.json").write_text(json.dumps(dict(
                spec=dict(seed=37, trees=200, objective="lambdarank"), full=True, trees=200, features=["exact_rank", "is_exact"],
            )), encoding="utf-8")
            with self.assertRaises(ValueError):
                bundle(linear_path, 0.001, {"new": choice_path}, None, root / "bad-seed", full_models=bad_full)

            out_bundle = root / "bundle"
            out_timing = root / "timing"
            bundle(linear_path, 0.001, {"new": choice_path}, None, out_bundle,
                   full_models=full_dir, timing_out=out_timing, deploy_seed=17)

            comp = json.loads((out_bundle / "comparison.json").read_text(encoding="utf-8"))
            self.assertIn("new.17", comp["policies"])
            self.assertIn("new.37", comp["policies"])
            self.assertEqual(comp["policies"]["new.17"]["method"], "D0")
            self.assertEqual(comp["policies"]["new.17"]["trees"], 200)

            timing = json.loads((out_timing / "comparison.json").read_text(encoding="utf-8"))
            self.assertIn("new.17", timing["policies"])
            self.assertNotIn("new.37", timing["policies"])

            release_dir = root / "release"
            exported = export_release(out_bundle, "new.17", release_dir, variant="f18-t200-ew5")
            model_file = release_dir / exported["model"]
            self.assertTrue(model_file.is_file())
            self.assertEqual(digest(model_file), exported["model_sha256"])
            self.assertEqual(exported["variant"], "f18-t200-ew5")
            self.assertGreaterEqual(len(frozen_files(out_bundle)), 3)
            self.assertGreaterEqual(len(frozen_files(release_dir)), 2)

    def test_compare_policies_honors_per_policy_minimum(self):
        from compare_policies import evaluate

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rule = dict(
                insertion=0.8, source_rank=1.0, input_bonus=0.25, length_cost=0.5,
                logarithmic=False, history_insertion=0.0, history_recency=0.25, history_length=0.5,
            )
            manifest = root / "comparison.json"
            manifest.write_text(json.dumps(dict(
                policies={
                    "B3": dict(method="B", rule=rule, bias=0, reserve=False, minimum=3),
                    "B2": dict(method="B", rule=rule, bias=0, reserve=False, minimum=2),
                },
                means={},
                comparisons=[["B2", "B3"]],
            )), encoding="utf-8")
            pool = root / "pool.jsonl"
            target = dict(
                id="doc:0", kind="word", left="", reading="とうき", surface="東京", in_dict=True,
                steps=[
                    step("と", candidate("と", exact=1)),
                    step("とう", candidate("党", exact=1), candidate("東京", completion=1, reading="とうき")),
                    step("とうき", candidate("東京", exact=1)),
                ],
            )
            pool.write_text(json.dumps(target, ensure_ascii=False) + "\n", encoding="utf-8")
            orders = root / "orders.jsonl"
            out = root / "out.json"
            args = SimpleNamespace(
                input=[pool], manifest=manifest, cohort="word", surname=False,
                sensitivity=False, orders=orders, documents=None, batch=16, out=out,
                policies=[(3, False)],
            )
            evaluate(args)
            rows = [json.loads(line) for line in orders.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(rows[1]["B3"], ["党"])
            self.assertIn("東京", rows[1]["B2"])

    def test_crossfit_base_imports_without_prepare_side_effect(self):
        import importlib
        import crossfit_base
        importlib.reload(crossfit_base)
        self.assertEqual(crossfit_base.doc_id("natreg:000:12:3"), "natreg:000:12")

    def test_crossfit_replay_reuse_checks_pack_connection_meta_and_jar_sha256(self):
        import crossfit_base
        from provenance import digest

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            part = root / "partition"
            models = root / "models"
            pack = root / "pack"
            part.mkdir()
            models.mkdir()
            pack.mkdir()

            train_src = root / "train.jsonl"
            dev_src = part / "dev.jsonl"
            train_src.write_text(json.dumps({"id": "natreg:0:1:0", "raw": "a"}) + "\n", encoding="utf-8")
            dev_src.write_text(json.dumps({"id": "natreg:0:2:0", "raw": "b"}) + "\n", encoding="utf-8")
            (part / "partition.json").write_text(json.dumps(dict(
                folds=3,
                populations=dict(
                    train=dict(source_sha256=digest(train_src), shard_sha256={}),
                    dev=dict(source_sha256=digest(dev_src), shard_sha256={"dev": digest(dev_src)}),
                ),
            )), encoding="utf-8")
            model_file = models / "dev.txt"
            model_file.write_text("m\n", encoding="utf-8")
            (models / "matrix.json").write_text(json.dumps(dict(
                source=digest(train_src), dev=digest(dev_src), folds=3,
            )), encoding="utf-8")
            (models / "dev.json").write_text(json.dumps(dict(
                documents=["natreg:0:1"], model_sha256=digest(model_file),
            )), encoding="utf-8")

            lattice = part / "dev-lattice.jsonl"
            lattice.write_text("{}\n", encoding="utf-8")
            pool = part / "dev-pool.jsonl"
            pool.write_text("{}\n", encoding="utf-8")
            conn = root / "connection.bin"
            conn_json = root / "connection.json"
            conn.write_bytes(b"\x00\x00\x00\x00")
            conn_json.write_text(json.dumps({"size": 1}), encoding="utf-8")
            table = pack / "table.bin"
            table.write_bytes(b"v1")
            (pack / "meta.txt").write_text("V=1\n", encoding="utf-8")
            binary = root / "jc.exe"
            binary.write_bytes(b"bin")
            jar = root / "conv.jar"
            jar.write_bytes(b"jar")

            base_receipt = dict(
                source=digest(dev_src),
                model=digest(model_file),
                lattice=digest(lattice),
                connection=digest(conn),
                connection_meta=digest(conn_json),
                pack=crossfit_base.pack_fingerprint(pack),
                backend="go",
                binary_sha256=digest(binary),
                pool=digest(pool),
            )
            (part / "dev-pool.json").write_text(json.dumps(base_receipt), encoding="utf-8")

            args = SimpleNamespace(
                shard="dev", partition=part, models=models, pack=pack, connection=conn,
                backend="go", binary=binary, phone=None, jar=None, jar_sha256=None, name_probes=False,
            )
            crossfit_base.replay(args)

            # Mutating a pack table without touching meta.txt must invalidate reuse.
            table.write_bytes(b"v2")
            with self.assertRaises(ValueError):
                crossfit_base.replay(args)
            table.write_bytes(b"v1")

            # Mutating connection.json must invalidate reuse.
            conn_json.write_text(json.dumps({"size": 2}), encoding="utf-8")
            with self.assertRaises(ValueError):
                crossfit_base.replay(args)
            conn_json.write_text(json.dumps({"size": 1}), encoding="utf-8")

            # Java backend with mismatched --jar-sha256 must be rejected even on cache hit.
            java_receipt = dict(base_receipt, backend="java", converter_jar_sha256=digest(jar))
            del java_receipt["binary_sha256"]
            (part / "dev-pool.json").write_text(json.dumps(java_receipt), encoding="utf-8")
            java_args = SimpleNamespace(
                shard="dev", partition=part, models=models, pack=pack, connection=conn,
                backend="java", binary=None, phone=root, jar=jar, jar_sha256="0" * 64, name_probes=False,
            )
            with self.assertRaises(ValueError):
                crossfit_base.replay(java_args)
            java_args.jar_sha256 = digest(jar)
            crossfit_base.replay(java_args)


if __name__ == "__main__":
    unittest.main()
