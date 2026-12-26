from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from rivaltwin.inventory import discover, inventory


class InventoryTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory(dir=".")
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def test_scoped_discovery(self):
        for filename in ["Dataset of internal temperature during lithium-ion battery ageing (1).zip",
                         "bf6fksxpp2-2.zip", "personal.zip", "bf6fksxpp2.crdownload"]:
            (self.root / filename).touch()
        (self.root / "CoreTemperature_AgeingStudy").mkdir()
        (self.root / "unrelated" / "bf6fksxpp2").mkdir(parents=True)
        found = discover(self.root)
        self.assertEqual(len(found), 3)
        self.assertNotIn("personal.zip", found)

    def test_zip_is_metadata_only(self):
        f = self.root / "bf6fksxpp2-2.zip"
        with ZipFile(f, "w") as z:
            z.writestr("LoadProfileTesting/profile.mat", "PRIVATE_MARKER")
            z.writestr("ShortTermAgeing_100cycles/first.txt", "PRIVATE_MARKER")
            z.writestr("inner.zip", "PRIVATE_MARKER")
        data = f.read_bytes()
        r = inventory(f)
        self.assertEqual(r["file_count"], 3)
        self.assertEqual(r["branches"]["shorttermageing"], 1)
        self.assertEqual(r["unopened_archives"], 1)
        self.assertNotIn("PRIVATE_MARKER", str(r))
        self.assertEqual(list(self.root.iterdir()), [f])
        self.assertEqual(data, f.read_bytes())

    def test_folder(self):
        d = self.root / "LongTermAgeing_450cycles"
        d.mkdir()
        (d / "S4.txt").touch()
        self.assertEqual(inventory(self.root)["branches"], {"longtermageing": 1})

    def test_bad_zip_members(self):
        for n, names in enumerate([["../escape"], ["/root"], ["C:/data"], ["folder/X", "FOLDER/x"]]):
            p = self.root / f"{n}.zip"
            with ZipFile(p, "w") as z:
                for name in names:
                    z.writestr(name, "data")
            with self.assertRaises(ValueError):
                inventory(p)
