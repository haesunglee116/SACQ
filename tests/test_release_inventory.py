"""Release inventory consistency; no environment installation or model import."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('release_check',ROOT/'tools/release_check.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        (self.root/'gr00t_libero/sources').mkdir(parents=True)
        (self.root/'gr00t_libero/UNRESOLVED_IMPORTS.json').write_text('{}')

    def errors(self):
        return m.dependency_inventory_errors(self.root)

    def test_current_inventory_matches_sources(self):
        self.assertEqual(m.dependency_inventory_errors(ROOT),[])

    def test_present_source(self):
        (self.root/'gr00t_libero/sources/worker.py').write_text('')
        (self.root/'gr00t_libero/UNRESOLVED_IMPORTS.json').write_text(json.dumps({'dependency':['worker.py']}))
        self.assertEqual(self.errors(), [])

    def test_unresolved_source_path_must_exist_inside_bundle(self):
        (self.root/'outside.py').write_text('')
        (self.root/'gr00t_libero/UNRESOLVED_IMPORTS.json').write_text(json.dumps({'dependency':['missing.py','../../outside.py']}))
        self.assertEqual(len(self.errors()),2)
