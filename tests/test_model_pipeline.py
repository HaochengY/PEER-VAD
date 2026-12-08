"""Offline core-pipeline checks using only the Python standard library."""

import builtins
from contextlib import contextmanager, redirect_stdout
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
CORE_MODULES = (
    "model.track_state",
    "model.anomaly_detector",
    "model.decision_engine",
    "model.logic_flow",
    "model.memory_manager",
)
LEGACY_MODULES = {"checker", "huisu", "selfcheck700", "model.checker"}
STDLIB_DEPENDENCIES = {
    "datetime", "glob", "json", "math", "os", "re", "shutil", "subprocess", "time",
}


def module_stub(name, **attributes):
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    return module


@contextmanager
def isolated_core_modules(directory):
    """Load current project sources with isolated, non-computing ML dependencies.

    Real utils, Qwen helpers, grounding adapter, and model sources are executed.
    Only external packages, logging, and resource locations are substituted.
    patch.dict restores pre-existing modules and removes every temporary module.
    """
    sources = {name: ROOT / (name.replace(".", "/") + ".py")
               for name in (*CORE_MODULES, "utils", "qwen_api", "groundingdino_api")}
    numpy = module_stub("numpy", log=math.log)
    sklearn = module_stub("sklearn")
    metrics = module_stub("sklearn.metrics", roc_auc_score=mock.Mock())
    sklearn.metrics = metrics
    package = module_stub("model", __path__=[str(ROOT / "model")])
    stubs = {
        "numpy": numpy,
        "pandas": module_stub("pandas"),
        "torch": module_stub("torch"),
        "PIL": module_stub("PIL", Image=mock.Mock()),
        "sklearn": sklearn,
        "sklearn.metrics": metrics,
        "logger": module_stub("logger", get_logger=mock.Mock(return_value=mock.Mock())),
        "paths": module_stub(
            "paths", DATA_ROOT=str(directory / "datasets"),
            WORK_ROOT=str(directory / "outputs"),
            BASELINE_ROOT=str(directory / "baselines"),
            DINO_ROOT=str(directory / "grounding"), DINO_PYTHON=sys.executable,
        ),
        "model": package,
    }
    loaded = {}
    original_import = builtins.__import__

    def load(name):
        if name in loaded:
            return loaded[name]
        path = sources[name]
        module = module_stub(name, __file__=str(path), __package__=name.rpartition(".")[0])
        module.__dict__["__builtins__"] = dict(vars(builtins), __import__=guarded_import)
        loaded[name] = module
        sys.modules[name] = module
        exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
        return module

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name in LEGACY_MODULES:
            raise AssertionError(f"Core pipeline attempted a legacy import: {name}")
        if name in sources:
            module = load(name)
            return module if fromlist else sys.modules[name.split(".")[0]]
        if name not in stubs and name.split(".")[0] not in STDLIB_DEPENDENCIES:
            raise AssertionError(f"Unexpected external dependency: {name}")
        return original_import(name, globals, locals, fromlist, level)

    with mock.patch.dict(sys.modules):
        for name in {*sources, *LEGACY_MODULES}:
            sys.modules.pop(name, None)
        sys.modules.update(stubs)
        for name in CORE_MODULES:
            load(name)
        yield types.SimpleNamespace(
            modules=loaded, anomaly=loaded["model.anomaly_detector"],
            decision=loaded["model.decision_engine"], logic=loaded["model.logic_flow"],
            memory=loaded["model.memory_manager"], track=loaded["model.track_state"],
        )


class ModelPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="peer-vad-model-test-")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.output = redirect_stdout(io.StringIO())
        self.output.__enter__()
        self.addCleanup(self.output.__exit__, None, None, None)
        self.context = isolated_core_modules(self.directory)
        self.core = self.context.__enter__()
        self.addCleanup(self.context.__exit__, None, None, None)

    def frame(self, number):
        path = self.directory / "frames" / f"{number:03d}.jpg"
        path.parent.mkdir(exist_ok=True)
        path.touch()
        return str(path)

    def detector(self):
        return self.core.anomaly.AnomalyDetector(
            "sample", None, None, None, None, {}, None,
        )

    def test_core_closure_excludes_legacy_modules_and_restores_imports(self):
        self.assertTrue(set(CORE_MODULES).issubset(self.core.modules))
        self.assertIn("qwen_api", self.core.modules)
        self.assertIn("groundingdino_api", self.core.modules)
        self.assertTrue(LEGACY_MODULES.isdisjoint(sys.modules))
        names = {*self.core.modules, "model", "numpy", "torch", "PIL", "paths"}
        previous = {name: sys.modules[name] for name in names}
        with isolated_core_modules(self.directory) as nested:
            self.assertIsNot(nested.logic, self.core.logic)
        for name, module in previous.items():
            self.assertIs(sys.modules[name], module)

    def test_action_normalization(self):
        examples = {
            " Skating ": "skateboard", "cycling": "bicycle", "riding": "bicycle",
            "CAR": "car", "cart": "cart", "motorcycle": "motorcycle",
            "jogging": "posture", "lying": "posture", "jumping": "posture",
            "unknown": "unknown", "segway": "segway",
        }
        for action, expected in examples.items():
            with self.subTest(action=action):
                self.assertEqual(self.core.logic.normalize_action(action), expected)

    def test_persistent_crop_cache_avoids_repeated_inference(self):
        path = self.directory / "cache.json"
        detector = self.detector()
        with mock.patch.object(detector, "_call_vqa", return_value=0.85) as infer:
            with self.core.anomaly.PersistentCache(str(path)) as cache:
                self.assertEqual(detector.detect_single_crop("crop.jpg", "cart", cache), 0.85)
            with self.core.anomaly.PersistentCache(str(path)) as cache:
                self.assertFalse(cache.modified)
                self.assertEqual(detector.detect_single_crop("crop.jpg", "cart", cache), 0.85)
                self.assertFalse(cache.modified)
            infer.assert_called_once()
        self.assertEqual(json.loads(path.read_text())["crop.jpg"]["cart"], 0.85)

    def test_frame_cache_bypasses_all_experts(self):
        detector = self.detector()
        cached = {"s_action": True, "action": "cart", "prev_evidence": ["crop.jpg"]}
        detector.cache_result("001", "cart", cached)
        with mock.patch.object(self.core.logic, "run_expert_yolo") as yolo, \
                mock.patch.object(self.core.logic, "run_expert_vqa") as vqa, \
                mock.patch.object(self.core.logic, "run_expert_physics") as physics:
            result = self.core.logic.eval_frame_for_action(
                "Ped2", detector, "cart", self.frame(1), "001", "cache",
                "sample", str(self.directory), {}, self.core.track.TrackState("cart"),
            )
        self.assertIs(result, cached)
        self.assertTrue(result["cache"])
        yolo.assert_not_called()
        vqa.assert_not_called()
        physics.assert_not_called()

    def test_representative_expert_decisions(self):
        # Presence, stationarity, semantic confidence, and motion each matter.
        examples = [
            ("cart", 0.0, 0.9, 0.0, False, True),
            ("car", 0.8, 0.0, 0.0, True, False),
            ("car", 0.8, 0.0, 0.0, False, True),
            ("bicycle", 0.0, 0.0, 0.0, False, False),
            ("posture", 0.0, 0.0, 0.9, False, True),
            ("skateboard", 0.0, 0.8, 0.0, False, True),
        ]
        for action, presence, semantic, speed, stationary, expected in examples:
            with self.subTest(action=action, stationary=stationary):
                def yolo(*args):
                    args[-1].yolo_conf = presence

                def physics(*args):
                    args[-1].speed_val = speed
                    args[-1].is_static = stationary

                def vqa(*args):
                    scores = args[-1]
                    scores.vqa_conf = scores.real_vqa_conf = semantic
                    scores.detected_type = action

                with mock.patch.object(self.core.logic, "run_expert_yolo", side_effect=yolo), \
                        mock.patch.object(self.core.logic, "run_expert_physics", side_effect=physics), \
                        mock.patch.object(self.core.logic, "run_expert_vqa", side_effect=vqa):
                    result = self.core.logic.eval_frame_for_action(
                        "Ped2", self.detector(), action, self.frame(1), "001", "cache",
                        "sample", str(self.directory), {}, self.core.track.TrackState(action),
                    )
                self.assertEqual(result["s_action"], expected)
                self.assertEqual(result["action"], action)

    def test_memory_creation_merging_duplicates_and_persistence(self):
        manager = self.core.memory.MemoryManager(
            "sample", "AR", "test", str(self.directory / "results"),
        )
        evidence = self.directory / "001_1_dino_people.jpg"
        evidence.write_bytes(b"lightweight evidence fixture")
        first = manager.upload(self.frame(1), str(evidence), "cart")
        self.assertEqual((first[0], first[1], first[3]), ("cart_1", False, "NEW_NO_ANCHOR"))
        merged = manager.upload(self.frame(3), None, "cart", preferred_key="cart_1")
        self.assertEqual((merged[0], merged[1], merged[3]), ("cart_1", False, "MERGED_ANCHOR"))
        duplicate = manager.upload(self.frame(1), None, "cart", preferred_key="cart_1")
        self.assertTrue(duplicate[1])
        global_match = manager.upload(self.frame(4), None, "cart")
        self.assertEqual(global_match[3], "MERGED_GLOBAL")
        distant = manager.upload(self.frame(20), None, "cart", preferred_key="cart_1")
        self.assertEqual((distant[0], distant[3]), ("cart_2", "NEW_TOLERANCE"))
        forced = manager.upload(self.frame(5), None, "cart", preferred_key="cart_1", force_new=True)
        self.assertEqual((forced[0], forced[3]), ("cart_3", "NEW_FORCED"))
        self.assertEqual(manager.memory["cart_1"]["period"], [self.frame(i) for i in (1, 3, 4)])
        saved = Path(manager.memory_path)
        self.assertEqual(json.loads(saved.read_text()), manager.memory)
        self.assertFalse(Path(str(saved) + ".tmp").exists())
        self.assertEqual((saved.parent / "cart_1" / evidence.name).read_bytes(), evidence.read_bytes())

    def test_tracking_expires_candidates_and_promotes_consistent_identity(self):
        anchor = self.frame(1)
        memory = types.SimpleNamespace(memory={"cart_1": {"period": [self.frame(i) for i in range(1, 5)]}})
        state = self.core.track.TrackState("cart", max_gap=3, memory_manager=memory)
        state.initialize(anchor)
        self.assertTrue(state.is_tracking)
        self.assertEqual(state.patience, 2)
        state.create_new_candidate(self.frame(10))
        self.assertTrue(state.contains(self.frame(10)))
        winners = state.append_to_candidate(0, self.frame(11))
        self.assertEqual(winners, [self.frame(10), self.frame(11)])
        self.assertEqual(state.anchor_path, self.frame(11))
        self.assertEqual(state.candidates, [])
        state.candidates = [[self.frame(10)], [self.frame(18)]]
        state.clean_stale_candidates(self.frame(20))
        self.assertEqual(state.candidates, [[self.frame(18)]])
        self.assertIsNone(state.append_to_candidate(0, self.frame(30)))
        self.assertEqual(state.candidates, [])
        self.assertEqual(self.core.track.get_frame_idx("339_2_dino_people.jpg"), 339)

    def test_identity_deduplication_and_anchor_match(self):
        detector = self.detector()
        state = self.core.track.TrackState("cart")
        state.initialize(self.frame(1))
        state.candidates = [[self.frame(2)]]
        with mock.patch.object(detector, "_compare_faces", return_value=(None, 0.9)) as compare:
            self.assertIsNone(detector._verify_identity("shanghaitech", self.frame(2), state))
            compare.assert_not_called()
            matched = detector._verify_identity("shanghaitech", self.frame(3), state)
        self.assertEqual(matched, [self.frame(3)])
        self.assertEqual(state.anchor_path, self.frame(3))
        self.assertEqual(state.candidates, [])

    def test_bidirectional_propagation_batches_and_failure_stop(self):
        for number in range(9):
            self.frame(number)
        for direction, delta in (("forward", 1), ("backward", -1)):
            for tracking in (False, True):
                with self.subTest(direction=direction, tracking=tracking):
                    state = self.core.track.TrackState("cart")
                    if tracking:
                        state.initialize(self.frame(4))
                    evidence = [f"{i:03d}_1_dino_people.jpg" for i in (4, 4 + delta, 4 + 2 * delta)]
                    results = [
                        {"s_action": True, "action": "cart", "prev_evidence": evidence[:2]},
                        {"s_action": True, "action": "cart", "prev_evidence": evidence[2], "cache": True},
                        {"s_action": False, "action": "cart", "prev_evidence": None},
                        {"s_action": False, "action": "cart", "prev_evidence": None},
                    ]
                    manager = types.SimpleNamespace(memory={"cart_1": {"period": []}}, upload=mock.Mock(
                        side_effect=[("cart_2", stop, 5, "MERGED_ANCHOR") for stop in (False, True, False)],
                    ))
                    with mock.patch.object(self.core.logic, "eval_frame_for_action", side_effect=results) as evaluate:
                        last = self.core.logic.rollback_for_action(
                            "Ped2", self.detector(), manager, direction, "cart", "cart_1", "cache",
                            self.frame(4), "sample", str(self.directory), {}, str(self.directory / "results"),
                            None, 2, state, rollback_frames=10,
                        )
                    self.assertEqual(last, evidence[-1])
                    self.assertEqual(evaluate.call_count, 4)
                    self.assertEqual([call.kwargs["frame_name"] for call in evaluate.call_args_list],
                                     [f"{4 + i * delta:03d}" for i in range(4)])
                    uploads = [call.kwargs for call in manager.upload.call_args_list]
                    self.assertEqual([call["preferred_key"] for call in uploads], ["cart_1", "cart_2", "cart_2"])
                    self.assertEqual([call["img_name"] for call in uploads],
                                     [self.frame(i) for i in (4, 4 + delta, 4 + 2 * delta)])
                    self.assertTrue(all(call["force_new"] is False for call in uploads))


if __name__ == "__main__":
    unittest.main()
