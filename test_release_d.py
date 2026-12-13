from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import release_d


class TestRelease(TestCase):
    def test_extra_file_rejected(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for filename in release_d.FILES:
                (folder / filename).write_bytes(b"")
            (folder / "train.jsonl").touch()
            self.assertRaises(ValueError, release_d.verify, folder)

    def test_drift_rejected(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            files = {k: b"ok" for k in release_d.FILES}
            for filename, raw in files.items():
                (folder / filename).write_bytes(raw)
            with mock.patch.object(release_d, "package", return_value=files):
                self.assertEqual(release_d.verify(folder), files)
                (folder / "README.md").write_bytes(b"changed")
                self.assertRaises(ValueError, release_d.verify, folder)

    def test_link_rejected_even_when_bytes_match(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            files = {k: b"ok" for k in release_d.FILES}
            for filename, raw in files.items():
                (folder / filename).write_bytes(raw)
            (folder / "NOTICE").unlink()
            (folder / "NOTICE").symlink_to("LICENSE")
            with mock.patch.object(release_d, "package", return_value=files):
                self.assertRaises(ValueError, release_d.verify, folder)
