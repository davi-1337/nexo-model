"""Local lifecycle tests. No network access, Linux host or provider account needed."""

import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runner

HERE = Path(__file__).resolve().parent
REPO = runner.REPO
TEMP = HERE / ".local"
TEMP.mkdir(exist_ok=True)


def sandbox(path):
    root = Path(path)
    (root / "lab/linux").mkdir(parents=True)
    for file in ("kit.sh", "runner.py", "vast.sh", "pull.sh"):
        shutil.copy2(HERE / file, root / "lab/linux" / file)
    for file in ("v2edit", "edit_actions.py", "cleanup.py"):
        (root / file).symlink_to(REPO / file)
    (root / runner.base.ROOT).mkdir(parents=True)
    for link in (runner.CORPUS, runner.base.BASE):
        (root / link).symlink_to(REPO / link)
    return root


class Controls(unittest.TestCase):
    def test_provider_dry_run(self):
        for action in ("stop", "destroy"):
            result = subprocess.check_output(
                [HERE / "vast.sh", action, "123"], text=True
            )
            self.assertIn("Dry run only", result)
            self.assertIn(action + " instance 123", result)
        for args in (
            ["destroy", "all"],
            ["destroy", "1", "2"],
            ["destroy", "-1"],
            ["delete", "123"],
            ["stop", "0"],
        ):
            self.assertNotEqual(
                subprocess.run(
                    [HERE / "vast.sh", *args], check=False, capture_output=True
                ).returncode,
                0,
            )

    def test_name_boundaries(self):
        for bad in ("base", "env", "../folder", "/tmp/run", "*", "a b"):
            with self.assertRaises(ValueError):
                runner.folder(bad)

    def test_invalid_archive(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as directory:
            path = Path(directory) / "archive.tar.gz"
            for name in ("../file", "selected-374.json", "report.json"):
                with tarfile.open(path, "w:gz") as tar:
                    info = tarfile.TarInfo(name)
                    info.size = 2
                    tar.addfile(info, io.BytesIO(b"{}"))
                with self.assertRaises(ValueError):
                    runner.unpack(path, runner.base.sha(path))
                with self.assertRaises(ValueError):
                    runner.unpack(path, "0" * 64)

    def test_lock_files(self):
        requirements = (REPO / "v2edit/requirements.txt").read_text().splitlines()
        for name, backend in (("cuda", "cu132"), ("cpu", "cpu")):
            listing = (HERE / (name + ".txt")).read_text().splitlines()
            for pin in requirements:
                if pin.startswith("torch=="):
                    pin += "+" + backend
                self.assertIn(pin + " " + chr(92), listing)
                self.assertIn(
                    "--hash=sha256:", listing[listing.index(pin + " " + chr(92)) + 1]
                )

    def test_checkpoint_round_trip(self):
        """Exercise the same optimizer and epoch loader with a tiny local tensor."""
        import torch

        from v2edit.train import Ranker, optimizer, resume, save_state

        with tempfile.TemporaryDirectory(dir=TEMP) as directory:
            work = Path(directory)
            run = work / "run"
            prefix = run / "strict/lexical"
            prefix.mkdir(parents=True)
            model = Ranker(False)
            opt = optimizer(model)
            data = torch.zeros(2, 3, 512)
            mask = torch.ones(2, 3, dtype=torch.bool)
            model(data, mask).sum().backward()
            opt.step()
            save_state(prefix / "warm.pt", model, opt, 1, "tiny")
            (prefix / "warm.json").write_text("[0.11]")
            (prefix / "private.log").write_text("unused")
            archive = work / "tiny.tar.gz"
            runner.bundle(run, archive, "snapshot")
            runner.unpack(archive, runner.base.sha(archive), work / "restored")
            restored = Ranker(False)
            new_opt = optimizer(restored)
            file = work / "restored/strict/lexical/warm.pt"
            self.assertEqual(resume(file, restored, new_opt, "tiny"), 1)
            self.assertTrue(
                all(
                    torch.equal(a, b)
                    for a, b in zip(
                        model.parameters(), restored.parameters(), strict=True
                    )
                )
            )
            self.assertEqual(
                new_opt.state_dict()["param_groups"], opt.state_dict()["param_groups"]
            )
            with self.assertRaises(ValueError):
                resume(file, restored, new_opt, "different")
            self.assertFalse((work / "restored/strict/lexical/private.log").exists())


@unittest.skipUnless(
    os.environ.get("EDIT_INTEGRATION") == "1",
    "set EDIT_INTEGRATION=1 for the full CPU run",
)
class CpuIntegration(unittest.TestCase):
    def test_full_cycle(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as directory:
            root = sandbox(directory)
            env = {**os.environ, "EDIT_PYTHON": sys.executable}

            def kit(*args):
                return subprocess.run(
                    ["lab/linux/kit.sh", "cpu", *args], env=env, cwd=root, check=True
                )

            kit("start", "clean")
            kit("check", "clean")
            run = root / runner.base.ROOT / "clean"
            # Drop one completed branch only from the temporary transfer source.
            # The resumed trainer must reconstruct this branch from its warm epoch.
            detached = run / "expanded/lexical"
            (detached / "supervised.pt").rename(root / "held.pt")
            (detached / "supervised.json").rename(root / "held.json")
            archive = root / "epochs.tar.gz"
            kit("snapshot", "clean", archive)
            kit("restore", "rebuilt", archive, runner.base.sha(archive))
            kit("resume", "rebuilt")
            rebuilt = root / runner.base.ROOT / "rebuilt"
            for head in runner.HEADS:
                self.assertEqual(
                    (run / head / "model.safetensors").read_bytes(),
                    (rebuilt / head / "model.safetensors").read_bytes(),
                )
            self.assertEqual(
                (root / "held.json").read_bytes(),
                (rebuilt / "expanded/lexical/supervised.json").read_bytes(),
            )
            (rebuilt / "predictions.json").write_text("excluded")
            export = root / "models.tar.gz"
            kit("export", "rebuilt", export)
            kit("verify", export, runner.base.sha(export))
            with tarfile.open(export) as tar:
                self.assertEqual(set(tar.getnames()), set(runner.EXPORT))
                self.assertTrue(
                    all(not m.uname and not m.gname for m in tar.getmembers())
                )
            # Local copy stub for the transfer wrapper. No connection to any host.
            scp = root / "scp"
            scp.write_text('#!/bin/sh\ncp "$TEST_SOURCE" "$6"\n')
            scp.chmod(0o755)
            env.update(
                PATH=str(root) + os.pathsep + os.environ["PATH"],
                TEST_SOURCE=str(archive),
            )
            subprocess.run(
                [
                    "lab/linux/pull.sh",
                    "training",
                    "/work/epochs.tar.gz",
                    runner.base.sha(archive),
                    "copy",
                ],
                env=env,
                cwd=root,
                check=True,
            )
            self.assertEqual(
                runner.base.sha(archive),
                runner.base.sha(root / ".local/v2/linux/received/copy.tar.gz"),
            )


if __name__ == "__main__":
    os.chdir(REPO)
    unittest.main(verbosity=2)
