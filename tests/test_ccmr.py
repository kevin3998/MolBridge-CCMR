"""Small deterministic checks with synthetic packets and no language model."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from ccmr import fixed_space, rank_gradient, scoring
from ccmr.packets import packet_archive
from ccmr.prompts import compiled_inputs
from ccmr.wording_consensus import equal_weight_mean


class RetrievalTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.space = root / "space.npz"
        self.query = root / "query.npz"
        self.archive = root / "samples.npz"
        self.output = root / "top.csv"
        self.packets = np.zeros((3, 16, 768), dtype=np.float32)
        self.packets[:, 0, 0] = (1, 4, 4)
        ids = ["c", "b", "a"]
        np.savez(self.archive, packets=self.packets, ids=ids)
        manifest = root / "manifest"
        universe = root / "universe"
        manifest.write_text("synthetic manifest")
        universe.write_text("synthetic universe")
        records = [{"molecule_hash": i} for i in ids]
        with patch.object(fixed_space, "library_packets", return_value=[(records, self.packets)]):
            fixed_space.prepare(manifest, universe, self.space)
        origin, meta = fixed_space.load_space(self.space)
        self.assertEqual(origin[0, 0], 3)
        gradient = np.zeros_like(origin)
        gradient[0, 0] = 2
        self.metadata = dict(format=scoring.FORMAT, space_sha256=meta["space_sha256"],
                             origin_sha256=scoring.sha256_bytes(origin.tobytes()))
        np.savez(self.query, origin=origin, gradient=gradient, intercept=0.5,
                 metadata=json.dumps(self.metadata))

    def test_centered_score_and_tie_break(self):
        rank_gradient.main(self.query, self.space, self.output, 3, packets_path=self.archive)
        with self.output.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["molecule_id"] for r in rows], ["a", "b", "c"])
        self.assertEqual([float(r["score"]) for r in rows], [2.5, 2.5, -3.5])

    def test_rejects_wrong_space(self):
        query, meta = scoring.load_query(self.query)
        meta["space_sha256"] = "another space"
        np.savez(self.query, **query, metadata=json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "same fixed molecular space"):
            rank_gradient.main(self.query, self.space, self.output, 3, packets_path=self.archive)

    def test_duplicate_ids_are_rejected(self):
        np.savez(self.archive, packets=self.packets, ids=["x", "x", "y"])
        with self.assertRaisesRegex(ValueError, "unique"):
            packet_archive(self.archive)


class ObjectiveTests(TestCase):
    def test_two_answer_orders(self):
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return messages[-1]["content"]

            def encode(self, text, **kwargs):
                return list(map(ord, text))

        a, b = compiled_inputs(Tokenizer(), {"context": "cell", "objective": "limit reactions"})
        self.assertEqual(a[0], b[0])
        self.assertNotEqual(a[1], b[1])
        self.assertEqual(a[2], b[2][::-1])

    def test_consensus_precision(self):
        values = np.array([[1e8, 1], [1, 3], [-1e8, 5]], dtype=np.float32)
        np.testing.assert_allclose(equal_weight_mean(values), [1 / 3, 3])

    def test_registered_wordings(self):
        definitions = Path(__file__).resolve().parents[1] / "scenarios/ncm811_li_high_voltage/definition"
        small, large = [json.loads((definitions / (name + ".json")).read_text())
                        for name in ("ncm811_wordings", "ncm811_wordings_k32")]
        self.assertEqual(small["objective"], large["objective"])
        self.assertEqual(len(small["paraphrases"]), 16)
        self.assertEqual(len(large["paraphrases"]), 32)
        self.assertEqual(small["paraphrases"], large["paraphrases"][:16])
