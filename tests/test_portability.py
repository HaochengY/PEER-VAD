"""Offline checks for configuration and release entry points; no model imports."""

import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]


def source_function(filename, name, namespace):
    tree = ast.parse((ROOT / filename).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), filename, "exec"), namespace)
    return namespace[name]


class PortabilityTests(unittest.TestCase):
    def test_environment_roots_and_checkpoint_override(self):
        environment = {k: v for k, v in os.environ.items() if not k.startswith("PEER_VAD_")}
        environment.update({
            "PEER_VAD_DATA_ROOT": "/path/to/your/data with spaces",
            "PEER_VAD_MODEL_ROOT": "/path/to/your/model directory",
            "PEER_VAD_QWEN_MODEL": "/path/to/your/specific checkpoint",
        })
        command = "import paths,json; print(json.dumps([paths.DATA_ROOT,paths.MODEL_ROOT,paths.QWEN_MODEL,paths.DINO_PYTHON]))"
        result = subprocess.run([sys.executable, "-c", command], cwd=ROOT, env=environment, text=True, capture_output=True, check=True)
        self.assertEqual(json.loads(result.stdout), [
            "/path/to/your/data with spaces", "/path/to/your/model directory",
            "/path/to/your/specific checkpoint", str(Path(sys.executable).resolve()),
        ])

    def test_cli_arguments_are_honored(self):
        parse = source_function("run.py", "parse_args", {
            "argparse": argparse, "os": os, "DATA_ROOT": "datasets",
            "WORK_ROOT": "work", "QWEN_MODEL": "checkpoint", "YOLO_WEIGHTS": "detector",
        })
        args = parse(["--dataset", "Ped2", "--benchmark", "AR", "--version", "release-test", "--mem_version", "3", "--model_path", "custom-model"])
        self.assertEqual((args.dataset, args.benchmark, args.version, args.mem_version, args.model_path), ("Ped2", "AR", "release-test", "3", "custom-model"))
        self.assertEqual(args.speed_dict, os.path.join("work", "test_speed_error_Pred2.json"))

    def test_relative_resource_root_becomes_absolute(self):
        environment = os.environ.copy()
        environment["PEER_VAD_DATA_ROOT"] = "datasets with spaces"
        command = "import paths; print(paths.DATA_ROOT)"
        result = subprocess.run([sys.executable, "-c", command], cwd=ROOT, env=environment, text=True, capture_output=True, check=True)
        self.assertEqual(result.stdout.strip(), str(ROOT / "datasets with spaces"))

    def test_help_works_without_loading_models(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = subprocess.run([sys.executable, str(ROOT / "run.py"), "--help"], cwd=temporary, text=True, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--model_path", result.stdout)

    def test_launcher_works_from_another_directory(self):
        with tempfile.TemporaryDirectory(prefix="peer vad ") as temporary:
            directory = Path(temporary)
            recorder = directory / "record.jsonl"
            executable = directory / "fake python"
            executable.write_text(
                "#!/usr/bin/env python3\nimport json,os,sys\n"
                "with open(os.environ['PEER_VAD_TEST_RECORD'],'a') as f:\n"
                " f.write(json.dumps({'cwd':os.getcwd(),'args':sys.argv[1:]})+'\\n')\n"
            )
            executable.chmod(0o755)
            environment = os.environ.copy()
            environment.update({"PYTHON_BIN": str(executable), "PEER_VAD_TEST_RECORD": str(recorder), "DATASET": "Ped2", "MEM_VERSION": "7"})
            subprocess.run(["bash", str(ROOT / "run.sh")], cwd=directory, env=environment, capture_output=True, text=True, check=True, timeout=10)
            commands = [json.loads(line) for line in recorder.read_text().splitlines()]
        self.assertEqual(len(commands), 2)
        self.assertEqual([c["args"][0] for c in commands], ["generate_ar_based_mem.py", "run.py"])
        self.assertTrue(all(Path(c["cwd"]).resolve() == ROOT for c in commands))
        self.assertTrue(all("7" in c["args"] for c in commands))

    def test_missing_email_credentials_never_connect(self):
        for filename in ["utils.py", "selfcheck700.py"]:
            with self.subTest(filename=filename):
                send = source_function(filename, "send_email", {"os": os})
                with mock.patch.dict(os.environ, {}, clear=True), mock.patch("smtplib.SMTP_SSL") as smtp:
                    with self.assertRaises(RuntimeError):
                        send("Offline notification check")
                    smtp.assert_not_called()

    def test_configured_email_uses_only_the_mocked_transport(self):
        send = source_function("utils.py", "send_email", {"os": os})
        with mock.patch.dict(os.environ, {
            "PEER_VAD_SMTP_USERNAME": "sender@example.com", "PEER_VAD_SMTP_PASSWORD": "test-only",
            "PEER_VAD_SMTP_RECIPIENT": "recipient@example.com",
        }, clear=True), mock.patch("smtplib.SMTP_SSL") as smtp:
            send("Offline notification check")
            server = smtp.return_value.__enter__.return_value
            server.login.assert_called_once_with("sender@example.com", "test-only")
            self.assertEqual(server.sendmail.call_args.args[:2], ("sender@example.com", ["recipient@example.com"]))

    def test_empty_email_recipient_defaults_to_sender(self):
        send = source_function("utils.py", "send_email", {"os": os})
        with mock.patch.dict(os.environ, {
            "PEER_VAD_SMTP_USERNAME": "sender@example.com", "PEER_VAD_SMTP_PASSWORD": "test-only",
            "PEER_VAD_SMTP_RECIPIENT": "",
        }, clear=True), mock.patch("smtplib.SMTP_SSL") as smtp:
            send("Offline notification check")
            server = smtp.return_value.__enter__.return_value
            self.assertEqual(server.sendmail.call_args.args[1], ["sender@example.com"])

    def test_grounding_paths_remain_single_arguments_and_failures_surface(self):
        sys.path.insert(0, str(ROOT))
        try:
            import groundingdino_api as grounding
        finally:
            sys.path.pop(0)
        import subprocess as process_module
        with mock.patch.object(grounding, "DINO_ROOT", "/path/to/your/dino {version} directory"), mock.patch.object(grounding, "DINO_PYTHON", "/path/to/your/python directory/python"):
            with mock.patch.object(grounding.subprocess, "run") as run:
                grounding.invoke_grounding("image with spaces.jpg", "a person's {object}", "crop name", "output folder")
                arguments = run.call_args.args[0]
                self.assertEqual(arguments[0], "/path/to/your/python directory/python")
                self.assertIn("/path/to/your/dino {version} directory/demo/inference_on_a_image.py", arguments)
                self.assertIn("a person's {object}", arguments)
                self.assertTrue(run.call_args.kwargs["check"])
                self.assertNotIn("shell", run.call_args.kwargs)
            with mock.patch.object(grounding.subprocess, "run", side_effect=process_module.CalledProcessError(2, "mock-adapter")):
                with self.assertRaises(process_module.CalledProcessError):
                    grounding.invoke_grounding("image.jpg", "person", "crop", "output")


if __name__ == "__main__":
    unittest.main()
