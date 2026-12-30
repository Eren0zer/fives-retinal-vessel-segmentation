"""Run only synthetic final-evaluation checks; compact result, text logs only."""
import argparse,contextlib,io,json,sys,unittest
from pathlib import Path
from .common import ROOT,sources,write

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=ROOT/'operations/final_eval_v1');args=parser.parse_args()
    ops=args.out.resolve()
    if not ops.is_relative_to((ROOT/'operations').resolve()):raise ValueError('Validation receipts must stay in operations')
    ops.mkdir(exist_ok=False)
    stream=io.StringIO();suite=unittest.defaultTestLoader.loadTestsFromName('research.final_eval_v1.test_final')
    with contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    (ops/'synthetic_checks.log').write_text(stream.getvalue(),encoding='utf-8')
    report=dict(status='PASS' if result.wasSuccessful() else 'FAIL',tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),scope='Synthetic arrays, temporary PNGs and tiny artificial checkpoints only; no official-test pixels/inference',source_files=sources(),official_test_run=False)
    write(ops/'synthetic_checks.json',report);print(json.dumps({k:v for k,v in report.items() if k!='source_files'}));return 0 if result.wasSuccessful() else 1
if __name__=='__main__':sys.exit(main())
