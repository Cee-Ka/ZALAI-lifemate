import hashlib
import json
import os
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path

from scripts.setup.restore_weights_from_archive import restore_from_archive


class FinalV4DockerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "repo"
        self.root.mkdir()
        (self.root / "docker").mkdir()
        (self.root / "docker/build.sh").write_bytes(Path("docker/build.sh").read_bytes())
        (self.root / "docker/flags.sh").write_bytes(Path("docker/flags.sh").read_bytes())
        (self.root / "docker/Dockerfile").write_bytes(Path("docker/Dockerfile").read_bytes())
        (self.root / ".dockerignore").write_bytes(Path(".dockerignore").read_bytes())
        (self.root / "configs").mkdir()
        (self.root / "configs/final_v4.sh").write_bytes(Path("configs/final_v4.sh").read_bytes())
        (self.root / "scripts/setup").mkdir(parents=True)
        for rel in (
            "pyproject.toml",
            "README.md",
            "data/train+public_test/public_test/public_test.jsonl",
            "src/lifemate/schema_guidance.py",
            "src/lifemate/agent.py",
            "src/lifemate/docker_predict.py",
        ):
            self._touch(rel)

        (self.root / "outputs/final_v4/zalai_v4_sg1_stage/llm_base").mkdir(parents=True)
        for rel in (
            "models/qwen3.5-4b/config.json",
            "models/qwen3.5-4b/model.safetensors-00001-of-00002.safetensors",
        ):
            self._touch(rel)
            os.symlink(
                os.path.relpath(self.root / rel, self.root / "outputs/final_v4/zalai_v4_sg1_stage/llm_base"),
                self.root / "outputs/final_v4/zalai_v4_sg1_stage/llm_base" / Path(rel).name,
            )
        for rel in (
            "outputs/final_v4/zalai_v4_sg1_stage/models/asr-gipformer/tokens.txt",
            "outputs/final_v4/zalai_v4_sg1_stage/models/llm-lora-v4/adapter_config.json",
            "outputs/final_v4/zalai_v4_sg1_stage/models/llm-lora-v4/adapter_model.safetensors",
        ):
            self._touch(rel)

        self.bin = Path(self.temp.name) / "bin"
        self.bin.mkdir()
        self.calls = Path(self.temp.name) / "docker_calls.txt"
        self.context = Path(self.temp.name) / "build_context.tar"
        docker = self.bin / "docker"
        docker.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "printf '%s\\n' \"$*\" >> \"$DOCKER_CALLS\"\n"
            "if [[ \"$1\" == image && \"$2\" == inspect ]]; then\n"
            "  if [[ \"${EXISTING_IMAGE:-}\" == \"$3\" ]]; then exit 0; fi\n"
            "  exit 1\n"
            "fi\n"
            "if [[ \"$1\" == build ]]; then cat > \"$DOCKER_CONTEXT\"; fi\n"
            "if [[ \"$1\" == save ]]; then printf 'fake-tar-stream\\n'; fi\n",
            encoding="utf-8",
        )
        docker.chmod(0o755)

    def tearDown(self):
        self.temp.cleanup()

    def _touch(self, relative: str) -> None:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture\n", encoding="utf-8")

    def _run(self, target: str, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        env = {
            **os.environ,
            "TEAM": "ZALAI",
            "DOCKER": str(self.bin / "docker"),
            "DOCKER_CALLS": str(self.calls),
            "DOCKER_CONTEXT": str(self.context),
        }
        for key in ("SCHEMA_GUIDANCE", "LIFEMATE_SCHEMA_GUIDANCE", "TAG", "EXISTING_IMAGE", "OUT_DIR", "LIFEMATE_LIMIT"):
            env.pop(key, None)
        if extra_env:
            env.update(extra_env)
        return subprocess.run(["bash", "docker/build.sh", target], cwd=self.root, env=env, capture_output=True, text=True)

    def test_build_uses_isolated_v4_stage_only_and_freezes_sg1(self):
        res = self._run("build")
        self.assertEqual(res.returncode, 0, res.stderr)
        with tarfile.open(self.context, "r:") as context:
            names = context.getnames()
            base_cfg = context.getmember("outputs/final_v4/zalai_v4_sg1_stage/llm_base/config.json")
            self.assertTrue(base_cfg.isreg())
        self.assertIn("outputs/final_v4/zalai_v4_sg1_stage/llm_base/config.json", names)
        self.assertIn("outputs/final_v4/zalai_v4_sg1_stage/models/asr-gipformer/tokens.txt", names)
        self.assertIn("outputs/final_v4/zalai_v4_sg1_stage/models/llm-lora-v4/adapter_model.safetensors", names)
        self.assertFalse(any(n.startswith("data/") or ".cache" in n or "optimizer.pt" in n for n in names))
        calls = self.calls.read_text(encoding="utf-8")
        self.assertIn("--build-arg BASE_MODEL=outputs/final_v4/zalai_v4_sg1_stage/llm_base", calls)
        self.assertIn("--build-arg RELEASE=outputs/final_v4/zalai_v4_sg1_stage/models", calls)
        self.assertIn("--build-arg LIFEMATE_SCHEMA_GUIDANCE=1", calls)
        self.assertIn("-t zac2026_lifemate_zalai:v1", calls)

    def test_build_rejects_extra_lora_forbidden_artifact_and_existing_image(self):
        res_dup = self._run("build", {"EXISTING_IMAGE": "zac2026_lifemate_zalai:v1"})
        self.assertNotEqual(res_dup.returncode, 0)
        self.assertIn("refusing to overwrite existing image", res_dup.stderr)

        self._touch("outputs/final_v4/zalai_v4_sg1_stage/models/llm-lora-p1/adapter_model.safetensors")
        res_extra = self._run("build")
        self.assertNotEqual(res_extra.returncode, 0)
        self.assertIn("unexpected folder in staged models", res_extra.stderr)

    def test_build_rejects_forbidden_checkpoint_artifact(self):
        self._touch("outputs/final_v4/zalai_v4_sg1_stage/models/llm-lora-v4/optimizer.pt")
        res = self._run("build")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("forbidden artifact in staging dir", res.stderr)

    def test_offline_run_uses_network_none_and_refuses_nonempty_output(self):
        out_dir = self.root / "result_custom"
        res = self._run("test", {"OUT_DIR": str(out_dir), "LIFEMATE_LIMIT": "5"})
        self.assertEqual(res.returncode, 0, res.stderr)
        calls = self.calls.read_text(encoding="utf-8")
        self.assertIn("--network none", calls)
        self.assertIn("-e LIFEMATE_LIMIT=5", calls)
        self.assertIn("zac2026_lifemate_zalai:v1 bash /code/predict.sh", calls)

        self._touch("result_custom/submission.jsonl")
        self.calls.unlink()
        res_dup = self._run("test", {"OUT_DIR": str(out_dir)})
        self.assertNotEqual(res_dup.returncode, 0)
        self.assertIn("refusing to overwrite non-empty output", res_dup.stderr)
        self.assertFalse(self.calls.exists())

    def test_export_writes_atomic_archive_md5_sha256_and_refuses_overwrite(self):
        res = self._run("export")
        self.assertEqual(res.returncode, 0, res.stderr)
        arc = self.root / "zac2026_ZALAI.tar.gz"
        self.assertTrue(arc.is_file())
        self.assertTrue((self.root / "zac2026_ZALAI.tar.gz.md5").is_file())
        self.assertTrue((self.root / "zac2026_ZALAI.tar.gz.sha256").is_file())

        self.calls.unlink()
        res_dup = self._run("export")
        self.assertNotEqual(res_dup.returncode, 0)
        self.assertIn("refusing to overwrite existing archive", res_dup.stderr)
        self.assertFalse(self.calls.exists())

    def test_v4_flags_freeze_bf16_16384_single_lora_and_schema_guidance_on(self):
        code_root = Path(self.temp.name) / "code"
        (code_root / "configs").mkdir(parents=True)
        (code_root / "configs/final_v4.sh").write_bytes(Path("configs/final_v4.sh").read_bytes())
        flags_path = code_root / "flags.sh"
        flags_path.write_text(Path("docker/flags.sh").read_text(encoding="utf-8").replace("/code", str(code_root)), encoding="utf-8")
        host_polluted = {
            "PATH": os.environ.get("PATH", ""),
            "AGENT_BRANCH_A": "1",
            "LIFEMATE_BRANCH_A": "1",
            "LIFEMATE_AGENT_MEMORY": "1",
            "LIFEMATE_ENSEMBLE": "wrong:E1",
            "LIFEMATE_ORCHESTRATION": "E1",
            "LIFEMATE_RETRY_CAP": "9",
            "LIFEMATE_MAX_TURNS": "99",
            "LIFEMATE_DEADLINE": "999",
        }
        res = subprocess.run(
            [
                "bash",
                "-c",
                f'source "{flags_path}"; python3 -c "import json, os; print(json.dumps({{k: v for k, v in os.environ.items() if k.startswith(\'LIFEMATE_\')}}))"; '
                'printf "LORA_MODULES=%s\\n" "${LORA_MODULES[*]}"; printf "VLLM_FLAGS=%s\\n" "${VLLM_FLAGS[*]}"',
            ],
            env={**host_polluted, "LIFEMATE_SUBMISSION_CONFIG": "v4", "LIFEMATE_SCHEMA_GUIDANCE": "1"},
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        lines = res.stdout.splitlines()
        exported = json.loads(lines[0])
        self.assertEqual(exported["LIFEMATE_SUBMISSION_CONFIG"], "v4")
        self.assertEqual(exported["LIFEMATE_SCHEMA_GUIDANCE"], "1")
        self.assertEqual(exported["LIFEMATE_SERVED_MODEL"], "sft_v4_final")
        self.assertEqual(exported["LIFEMATE_ASR_DIR"], f"{code_root}/models/asr-gipformer")
        self.assertEqual(exported["LIFEMATE_ENSEMBLE"], "")
        self.assertEqual(exported["LIFEMATE_AGENT_MEMORY"], "0")
        self.assertEqual(exported["LIFEMATE_BRANCH_A"], "0")
        self.assertEqual(exported["LIFEMATE_ORCHESTRATION"], "E1P")
        self.assertEqual(exported["LIFEMATE_RETRY_CAP"], "2")
        self.assertEqual(exported["LIFEMATE_MAX_TURNS"], "10")
        self.assertEqual(exported["LIFEMATE_DEADLINE"], "27")
        self.assertEqual(exported["LIFEMATE_MERGE_SYSTEM"], "1")
        self.assertEqual(lines[1], f"LORA_MODULES=sft_v4_final={code_root}/models/llm-lora-v4")
        for token in ("--dtype bfloat16", "--max-model-len 16384", "--seed 42", "--max-loras 1"):
            self.assertIn(token, lines[2])

        for bad_sg in ("", "2", "true"):
            bad = subprocess.run(
                ["bash", "-c", f'source "{flags_path}"'],
                env={**host_polluted, "LIFEMATE_SUBMISSION_CONFIG": "v4", "LIFEMATE_SCHEMA_GUIDANCE": bad_sg},
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad.returncode, 0)

    def test_restore_weights_from_archive_verifies_hashes_and_rejects_tamper(self):
        lora_bytes = b"lora-weights-fixture"
        asr_bytes = b"asr-tokens-fixture"
        manifest = {
            "files": [
                {"relpath": "models/llm-lora-v4/adapter_model.safetensors", "sha256": hashlib.sha256(lora_bytes).hexdigest()},
                {"relpath": "models/asr-gipformer/tokens.txt", "sha256": hashlib.sha256(asr_bytes).hexdigest()},
            ]
        }
        manifest_path = Path(self.temp.name) / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        fake_docker = Path(self.temp.name) / "fake_docker"
        fake_docker.write_text(
            "#!/usr/bin/env python3\n"
            "import os, pathlib, sys\n"
            "args = sys.argv[1:]\n"
            "if args[0] == 'create':\n"
            "    print('ctr123')\n"
            "elif args[0] == 'cp':\n"
            "    src, dst = args[1], pathlib.Path(args[2])\n"
            "    dst.mkdir(parents=True, exist_ok=True)\n"
            "    if src.endswith('llm-lora-v4'):\n"
            "        data = b'tampered' if os.environ.get('TAMPER') == '1' else b'lora-weights-fixture'\n"
            "        (dst / 'adapter_model.safetensors').write_bytes(data)\n"
            "    elif src.endswith('asr-gipformer'):\n"
            "        (dst / 'tokens.txt').write_bytes(b'asr-tokens-fixture')\n"
            "elif args[0] == 'rm':\n"
            "    pass\n",
            encoding="utf-8",
        )
        fake_docker.chmod(0o755)

        out_dir = Path(self.temp.name) / "restored"
        res = restore_from_archive(
            archive=None,
            out_dir=out_dir,
            only="lora",
            skip_load=True,
            manifest_path=manifest_path,
            docker_bin=str(fake_docker),
        )
        self.assertEqual(res["verified_files"], 1)
        self.assertTrue((out_dir / "models/llm-lora-v4/adapter_model.safetensors").is_file())

        os.environ["TAMPER"] = "1"
        try:
            with self.assertRaises(ValueError):
                restore_from_archive(
                    archive=None,
                    out_dir=out_dir,
                    only="lora",
                    skip_load=True,
                    manifest_path=manifest_path,
                    docker_bin=str(fake_docker),
                )
        finally:
            os.environ.pop("TAMPER", None)


if __name__ == "__main__":
    unittest.main()
