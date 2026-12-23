"""Numerical checks for the main workflow. No model, device, or remote data."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from ccmr import dual
from ccmr.__main__ import rank, scenario
from ccmr.diagnostics import decompose
from ccmr.interpret import resolve, validate_request
from ccmr.library import ordering
from ccmr.properties import decode, mixed_score, PropertyIndex, validate


class MainlineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.rng = np.random.default_rng(44)
        self.scene = {"objective": "goal", "paraphrases": [
            {"id": k, "context": k} for k in ("p", "q")]}

    def bank(self):
        path = self.root / "bank.npz"
        meta = dict(space="unit", backend="weights", format=dual.FORMAT, scene=self.scene)
        np.savez(path, metadata=json.dumps(meta),
                 x=self.rng.normal(size=(2, 2, 16, 768)).astype("f4"),
                 z=self.rng.normal(size=(2, 2, 16, 2048)).astype("f4"))
        return path

    def test_dual_consensus_and_subset(self):
        path = self.bank()
        sub = dict(self.scene, paraphrases=self.scene["paraphrases"][:1])
        orders = dual.read_orders(path, sub, "unit", "weights")
        with np.load(path) as src:
            for v, k in zip(orders, ("x", "z")):
                expected = src[k][0].astype(float).mean(axis=0).astype("f4")
                np.testing.assert_array_equal(dual.consensus(v), expected.ravel())

    def test_bank_published_once(self):
        dest = self.root / "bank.npz"
        dual.write_bank(dest, test=np.ones(1))
        with self.assertRaises(FileExistsError):
            dual.write_bank(dest, test=np.zeros(1))
        with np.load(dest) as a:
            self.assertEqual(a["test"].item(), 1.)
        self.assertFalse(list(self.root.glob("*.partial")))

    def test_guard_bank_inputs(self):
        path = self.bank()
        for bad in (dict(self.scene, objective="new goal"),
                    dict(self.scene, paraphrases=[dict(id="p", context="changed")]),
                    dict(self.scene, paraphrases=self.scene["paraphrases"] * 2)):
            with self.assertRaises(ValueError):
                dual.read_orders(path, bad, "unit", "weights")
        with self.assertRaises(ValueError):
            dual.read_orders(path, self.scene, "wrong", "weights")
        with self.assertRaises(ValueError):
            dual.read_orders(path, self.scene, "unit", "different")

    def test_standardize_then_average(self):
        x = np.array([[1.], [2.], [5.]])
        z = np.array([[40.], [50.], [30.]])
        a, b, values = dual.score(x, z, np.ones(1), np.ones(1))
        np.testing.assert_allclose(values, dual.standardize(a + b))
        np.testing.assert_allclose(values, dual.score(x + 2, 5 * z - 3, np.ones(1), np.ones(1))[2])
        self.assertEqual(np.argmax(values), 1)
        with self.assertRaises(ValueError):
            dual.standardize(np.ones(4))

    def test_property_index(self):
        p = self.root / "field.npz"
        mu = np.tile(np.arange(3.)[:, None], (1, 5))
        np.savez(p, axes=list("FLIAS"), cid=[30, 20, 10], mu=mu, center=mu, residual=mu - 1)
        field = PropertyIndex(p)
        code = decode("lithium weak\nionization high 1")
        joint, product, cut = field.query(code, block=1)
        self.assertEqual(cut, {"L": 1., "I": 1.})
        np.testing.assert_allclose(field.query(code)[0], joint)
        self.assertGreater(np.max(np.abs(joint - product)), .01)
        up = field.query(decode("ionization high"))[0]
        down = field.query(decode("ionization low"))[0]
        np.testing.assert_allclose(up + down, np.ones(3))
        np.testing.assert_array_equal(ordering(field.cid, np.ones(3)), [2, 1, 0])
        np.testing.assert_allclose(mixed_score(np.array([2, 1, 2]), np.ones(3)), [.625, .25, .625])

    def test_mixed_no_implicit_properties(self):
        path = self.bank()
        matrices = [self.rng.normal(size=(5, 16 * dim)).astype("f4") for dim in (768, 2048)]
        lib = SimpleNamespace(space="unit", backend="weights", cid=np.arange(5),
                              matrices=lambda: matrices)
        _, value, channels, thresholds = rank(lib, self.scene, path, {})
        self.assertEqual(set(channels), {"dual", "packet", "adapted"})
        self.assertFalse(thresholds)
        self.assertIs(value, channels["dual"])
        lib.field = SimpleNamespace(query=lambda code: (np.ones(5), np.ones(5), {"S": 0}))
        _, mixed, _, _ = rank(lib, self.scene, path, {"S": [1, None]})
        np.testing.assert_allclose(mixed, mixed_score(value, np.ones(5)))
        _, explicit, channels, _ = rank(lib, None, None, {"S": [1, None]})
        self.assertEqual(set(channels), {"joint", "independent"})
        np.testing.assert_array_equal(explicit, np.ones(5))

    def test_bad_clauses(self):
        for bad in ("lithium high", "lithium weak\nlithium strong", "FSI strong nan", ""):
            with self.assertRaises(ValueError):
                decode(bad)
        for code in ({}, {"G": [1, None]}, {"F": [0, 1]}, {"F": [True, None]}):
            with self.assertRaises(ValueError):
                validate(code)
        with self.assertRaises(ValueError):
            validate_request({"goal": None, "code": {}})

    def test_known_function_never_adds_guessed_proxy(self):
        settings = {"goals": {"L": "reversible plating"}, "contexts": ["neutral"]}
        replies = iter(["lithium strong", "L: reversible plating"])
        parsed = resolve("Improve lithium reversibility", settings, lambda *args: next(replies))
        self.assertEqual(parsed["goal"], "reversible plating")
        self.assertEqual(parsed["code"], {})

    def test_routes_for_free_explicit_and_mixed_requests(self):
        settings = {"goals": {}, "contexts": ["neutral"]}
        def run(text, *outputs):
            replies = iter(outputs)
            return resolve(text, settings, lambda *args: next(replies))
        free = run("limit gassing", "UNSUPPORTED", "FREE limit gassing", "NONE")
        self.assertEqual((free["route"], free["code"]), ("FREE", {}))
        explicit = run("high IP", "ionization high", "PROPERTY", "NONE")
        self.assertIsNone(explicit["goal"])
        self.assertEqual(explicit["code"], {"I": [1, None]})
        mixed = run("high IP and limit gassing", "ionization high", "FREE limit gassing",
                    "limit gassing", "UNSUPPORTED")
        self.assertEqual(mixed["route"], "MIXED")
        self.assertEqual(mixed["goal"], "limit gassing")
        self.assertEqual(mixed["code"], {"I": [1, None]})
        with self.assertRaises(ValueError):
            run("high IP or low EA")
        with self.assertRaises(ValueError):
            run("ambiguous", "UNSUPPORTED", "UNSUPPORTED")

    def test_scene_selection(self):
        root = Path(__file__).resolve().parents[1]
        cfg = json.loads((root / "configs/ccmr_goals.json").read_text())
        original = json.loads((root / dual.DEFAULT_SCENE).read_text())
        self.assertEqual(scenario(root, dict(goal=cfg["goals"]["C"]), None), original)
        paired = [scenario(root, dict(goal=g), None, neutral=True) for g in cfg["goals"].values()]
        self.assertEqual(paired[0]["paraphrases"], paired[1]["paraphrases"])
        self.assertNotEqual(paired[0]["objective"], paired[1]["objective"])
        self.assertNotEqual(paired[0]["paraphrases"], original["paraphrases"])
        for goal in (cfg["goals"]["L"], "new function"):
            result = scenario(root, dict(goal=goal), None)
            self.assertEqual(result["objective"], goal)
            self.assertEqual([p["context"] for p in result["paraphrases"]], cfg["contexts"])

    def test_projection_reconstructs_and_does_not_modify_input(self):
        u = self.rng.normal(size=100)
        keep = u.copy()
        props = self.rng.normal(size=(100, 5))
        fit, r = decompose(u, props)
        np.testing.assert_allclose(fit + r, keep, atol=1e-14)
        np.testing.assert_array_equal(u, keep)
        np.testing.assert_allclose(props.T @ r, 0, atol=1e-12)
        self.assertAlmostEqual(float((props[:, 0] * props[:, 1]) @ r), 0., places=11)
