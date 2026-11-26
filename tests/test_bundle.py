import tempfile,unittest
from pathlib import Path
from fitflow.bundle import MODEL_REPO,MODEL_REVISION,bundle_path

class BundleTests(unittest.TestCase):
    def test_frozen_public_release(self):
        self.assertEqual(MODEL_REPO,'crystalseok/fit-and-flow')
        self.assertEqual(MODEL_REVISION,'c54cf533d4c61dc2d2e33fce9d48c653d168d5b3')

    def test_paths_cannot_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory).resolve()
            self.assertEqual(bundle_path(root,'processor/tokenizer.json'),root/'processor/tokenizer.json')
            for value in ('../outside.json',str(root.parent/'outside.json')):
                with self.assertRaises(ValueError):bundle_path(root,value)
