"""Tests. `python -m unittest discover -s tests -t .` and `python tests/run_all.py` run every folder in its own
process (see run_all.py)."""
import unittest


def load_tests(loader, standard_tests, pattern):
    from tests import run_all

    class Folders(unittest.TestCase):
        pass

    def make(name, argv):
        def test(self):
            self.assertEqual(run_all.run(name, argv), 0, f'test folder {name} failed (see its output above)')
        return test

    for name, argv in run_all.units():
        setattr(Folders, f'test_{name}', make(name, argv))
    return unittest.TestSuite([loader.loadTestsFromTestCase(Folders)])
