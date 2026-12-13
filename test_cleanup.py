import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cleanup


class GateTest(unittest.TestCase):
    def test_ablation(self):
        for source,target in [
            ("Enter snake case buffer size and run.", "Enter buffer_size and run."),
            ("Good. New line. Fine.", "Good.\nFine."),
            ("Thanks. Thanks. Thanks.", "Thanks."),
            ("Keep this?", "Keep this?"),
        ]:
            self.assertEqual(cleanup.predict(source,None,0),target)
            self.assertEqual(cleanup.predict(source,{"bias":-1},0),source)

    def test_reject_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/"train.jsonl"
            source.write_text("{}\n")
            with patch.object(cleanup,"SOURCE",source):
                self.assertRaises(ValueError,cleanup.read_train)

    @unittest.skipUnless(cleanup.SOURCE.exists(),"optional upstream training file")
    def test_retrain(self):
        train,dev=cleanup.read_train()
        self.assertEqual((len(train),len(dev)),(2714,623))
        with contextlib.redirect_stdout(io.StringIO()):
            gate=cleanup.fit(train)
        raw=(json.dumps(gate,sort_keys=True)+"\n").encode()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),cleanup.FROZEN)
