"""Run named safety/resume/data suites; no real experiment subprocess is launched."""
import sys
import unittest

import test_split_and_safety
import test_resume
import test_data_provenance
import test_output_provenance


if __name__ == '__main__':
    loader = unittest.TestLoader()
    suite = unittest.TestSuite([
        loader.loadTestsFromModule(test_split_and_safety),
        loader.loadTestsFromModule(test_resume),
        loader.loadTestsFromModule(test_data_provenance),
        loader.loadTestsFromModule(test_output_provenance),
    ])
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    print('INFRASTRUCTURE CHECKS: ' + ('PASS' if outcome.wasSuccessful() else 'FAIL'), flush=True)
    print('No FIVES model training or official-test performance was run.', flush=True)
    sys.exit(0 if outcome.wasSuccessful() else 1)
