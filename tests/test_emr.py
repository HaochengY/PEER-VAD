"""Offline EMR regression fixtures with standard-library dependency doubles.

These checks exercise orchestration and merge rules, not real image inference,
pretrained CLIP weights, NumPy kernels, or GPU behavior.
"""

from contextlib import nullcontext, redirect_stdout
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]


class Matrix:
    """Small numeric matrix double for the operations used by EMR."""

    def __init__(self, shape):
        self.shape = shape
        self.values = [[0.0] * shape[1] for _ in range(shape[0])]

    @classmethod
    def from_rows(cls, rows):
        result = cls((len(rows), len(rows[0]) if rows else 0))
        result.values = [list(row) for row in rows]
        return result

    def __getitem__(self, index):
        row, column = index
        return self.values[row][column]

    def __setitem__(self, index, value):
        row, column = index
        self.values[row][column] = value

    def __mul__(self, other):
        if self.shape != other.shape:
            raise ValueError("Matrix shapes must match")
        return Matrix.from_rows([
            [left * right for left, right in zip(a, b)]
            for a, b in zip(self.values, other.values)
        ])


def load_emr(cuda_available=False):
    """Import the current source with isolated doubles, without model packages."""
    numpy = types.ModuleType("numpy")
    numpy.zeros = Matrix
    numpy.dot = lambda a, b: sum(x * y for x, y in zip(a, b))
    numpy.linalg = types.SimpleNamespace(norm=lambda a: math.sqrt(sum(x * x for x in a)))
    numpy.exp = math.exp
    numpy.stack = lambda values: list(values)

    def mean(values, axis):
        if axis != 0:
            raise AssertionError("Unexpected mean axis")
        return [sum(row[i] for row in values) / len(values) for i in range(len(values[0]))]

    numpy.mean = mean
    clip = types.ModuleType("clip")
    clip.loads = []
    clip.encoded = []

    class ImageDouble:
        def __init__(self, path):
            self.path = str(path)

        def convert(self, mode):
            if mode != "RGB":
                raise AssertionError("Unexpected image mode")
            return self

    class TensorDouble:
        def __init__(self, image):
            self.image = image

        def unsqueeze(self, axis):
            if axis != 0:
                raise AssertionError("Unexpected tensor axis")
            return self

        def to(self, device):
            if device != ("cuda" if cuda_available else "cpu"):
                raise AssertionError("Unexpected device")
            return self

        def cpu(self):
            return self

        def numpy(self):
            return [[0.0, 1.0] if "bicycle" in self.image.path else [1.0, 0.0]]

    class ModelDouble:
        def encode_image(self, tensor):
            clip.encoded.append(tensor.image.path)
            return tensor

    def load(name, device):
        clip.loads.append((name, device))
        return ModelDouble(), TensorDouble

    clip.load = load
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: cuda_available)
    torch.no_grad = nullcontext
    pil = types.ModuleType("PIL")
    image = types.ModuleType("PIL.Image")
    image.open = ImageDouble
    pil.Image = image
    logger = types.ModuleType("logger")
    logger.get_logger = lambda name: types.SimpleNamespace(info=lambda message: None)
    dependencies = {"numpy": numpy, "torch": torch, "clip": clip,
                    "PIL": pil, "PIL.Image": image, "logger": logger}
    spec = importlib.util.spec_from_file_location("_peer_vad_emr_regression", ROOT / "emr.py")
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, dependencies):
        spec.loader.exec_module(module)
    return module, clip


class EMRTests(unittest.TestCase):
    def setUp(self):
        self.emr, self.clip = load_emr()
        temporary = tempfile.TemporaryDirectory(prefix="peer vad emr ")
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.video = "fixture-video"
        self.version = "fixture-version"

    def period(self, start, end):
        return [str(self.directory / "frames" / f"{frame:03d}.jpg")
                for frame in range(start, end + 1)]

    def event(self, start, end):
        return {"period": self.period(start, end)}

    def merged(self, start, end, sources, prefix, total):
        return {"period": self.period(start, end), "source_events": sources,
                "duration_sum": {prefix: total}, "majority_class": prefix}

    def run_emr(self, memory, evidence_counts=None, threshold=0.9):
        for key, count in (evidence_counts or {}).items():
            evidence = self.directory / "evidence" / self.video / self.version / key
            evidence.mkdir(parents=True)
            for path in memory[key]["period"][:count]:
                frame = Path(path).stem
                (evidence / f"{frame}_0.jpg").write_bytes(b"mocked image")
        memory_path = self.directory / "memory.json"
        memory_path.write_text(json.dumps(memory))
        with redirect_stdout(io.StringIO()):
            self.emr.EMR(str(self.directory / "evidence"), self.video, self.version,
                         str(memory_path), threshold=threshold, folder=str(self.directory))
        names = [f"emr_memory_{self.video}_{self.version}.json",
                 f"emr_new_2_memory_{self.video}_{self.version}.json"]
        self.assertTrue(all((self.directory / name).is_file() for name in names))
        return [json.loads((self.directory / name).read_text()) for name in names]

    def test_import_does_not_load_clip(self):
        self.assertEqual(self.clip.loads, [])
        self.assertIsNone(self.emr.clip_model)
        self.assertIsNone(self.emr.preprocess)

    def test_first_extraction_loads_once_and_reuses_encoder(self):
        self.assertEqual(self.emr.extract_clip_feat("skateboard.jpg"), [1.0, 0.0])
        self.assertEqual(self.emr.extract_clip_feat("bicycle.jpg"), [0.0, 1.0])
        self.assertEqual(self.clip.loads, [("ViT-B/32", "cpu")])
        self.assertEqual(self.clip.encoded, ["skateboard.jpg", "bicycle.jpg"])

    def test_available_cuda_device_is_forwarded_without_gpu_execution(self):
        module, clip = load_emr(cuda_available=True)
        self.assertEqual(clip.loads, [])
        self.assertEqual(module.extract_clip_feat("fixture.jpg"), [1.0, 0.0])
        self.assertEqual(clip.loads, [("ViT-B/32", "cuda")])

    def test_empty_memory_writes_both_empty_outputs_without_loading_clip(self):
        self.assertEqual(self.run_emr({}), [{}, {}])
        self.assertEqual(self.clip.loads, [])

    def test_missing_or_two_evidence_images_are_removed_before_extraction(self):
        memory = {"car_1": self.event(1, 8), "running_1": self.event(20, 28),
                  "empty_1": {"period": []}}
        self.assertEqual(self.run_emr(memory, {"car_1": 2}), [{}, {}])
        self.assertEqual(self.clip.loads, [])
        self.assertEqual(self.clip.encoded, [])

    def test_nearby_events_merge_and_fill_the_period_gap(self):
        memory = {"skateboard_1": self.event(1, 6), "skateboard_2": self.event(9, 14)}
        expected = {"skateboard_merged_1": self.merged(
            1, 14, ["skateboard_1", "skateboard_2"], "skateboard", 12)}
        outputs = self.run_emr(memory, {key: 3 for key in memory})
        self.assertEqual(outputs, [expected, expected])
        self.assertEqual(len(self.clip.encoded), 6)
        self.assertEqual(self.clip.loads, [("ViT-B/32", "cpu")])

    def test_three_frame_period_is_removed_after_feature_extraction(self):
        memory = {"running_1": self.event(1, 3)}
        self.assertEqual(self.run_emr(memory, {"running_1": 3}), [{}, {}])
        self.assertEqual(len(self.clip.encoded), 3)
        self.assertEqual(self.clip.loads, [("ViT-B/32", "cpu")])

    def test_active_threshold_keeps_temporally_distant_events_separate(self):
        memory = {"skateboard_1": self.event(1, 6), "skateboard_2": self.event(36, 41)}
        expected = {
            "skateboard_merged_1": self.merged(1, 6, ["skateboard_1"], "skateboard", 6),
            "skateboard_merged_2": self.merged(36, 41, ["skateboard_2"], "skateboard", 6),
        }
        # The legacy public argument does not replace the active 0.85 merge threshold.
        self.assertEqual(self.run_emr(memory, {key: 3 for key in memory}, threshold=0.5),
                         [expected, expected])

    def test_total_duration_and_continuity_choose_different_dominant_prefixes(self):
        memory = {"skateboard_1": self.event(1, 8), "skateboard_2": self.event(80, 87),
                  "bicycle_1": self.event(30, 41), "running_1": self.event(60, 62),
                  "car_1": self.event(100, 105)}
        counts = {key: 3 for key in memory}
        counts["car_1"] = 2
        primary, continuity = self.run_emr(memory, counts)
        self.assertEqual(primary, {
            "skateboard_merged_1": self.merged(1, 8, ["skateboard_1"], "skateboard", 8),
            "skateboard_merged_2": self.merged(80, 87, ["skateboard_2"], "skateboard", 8),
        })
        self.assertEqual(continuity, {
            "bicycle_merged_3": self.merged(30, 41, ["bicycle_1"], "bicycle", 12),
        })
        self.assertEqual(len(self.clip.encoded), 12)
        self.assertFalse(any("car_1" in path for path in self.clip.encoded))
        self.assertTrue(any("running_1" in path for path in self.clip.encoded))

    def test_safeguard_prevents_chain_merging(self):
        keys = ["skateboard_1", "skateboard_2", "skateboard_3"]
        similarity = Matrix.from_rows([[1.0, 0.95, 0.79], [0.95, 1.0, 0.94], [0.79, 0.94, 1.0]])
        with redirect_stdout(io.StringIO()):
            clusters = self.emr.merge_events_strict(self.video, keys, similarity, threshold=0.85)
        self.assertEqual(clusters, [["skateboard_1", "skateboard_2"], ["skateboard_3"]])

    def test_prefix_grouping_prevents_cross_class_merging(self):
        similarity = Matrix.from_rows([[1.0, 1.0], [1.0, 1.0]])
        with redirect_stdout(io.StringIO()):
            clusters = self.emr.merge_events_strict(
                self.video, ["skateboard_1", "bicycle_1"], similarity, threshold=0.85)
        self.assertEqual(clusters, [["skateboard_1"], ["bicycle_1"]])

    def test_temporal_decay_uses_boundary_distance_and_sigma_50(self):
        similarity = Matrix.from_rows([[1.0, 0.9], [0.9, 1.0]])
        memory = {"skateboard_1": self.event(1, 3), "skateboard_2": self.event(53, 55)}
        fused, decay = self.emr.fuse_similarity(similarity, list(memory), memory)
        self.assertEqual(decay[0, 0], 1.0)
        self.assertEqual(decay[1, 1], 1.0)
        self.assertAlmostEqual(decay[0, 1], math.exp(-0.5))
        self.assertAlmostEqual(decay[1, 0], math.exp(-0.5))
        self.assertAlmostEqual(fused[0, 1], 0.9 * math.exp(-0.5))


if __name__ == "__main__":
    unittest.main()
