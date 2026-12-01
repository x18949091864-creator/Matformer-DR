"""Same evaluation logic; explicit authorization + shared GPU1 lock at CLI."""
from .derive import populate
populate(globals(),'evaluate.py')
_frozen_main=main
def main():
    import sys
    from .runtime import exclusive_lock,validate_full_cpu_report,PREP,require
    if '-h' in sys.argv or '--help' in sys.argv:return _frozen_main()
    require('--user-authorized-evaluation' in sys.argv and '--user-authorized-gpu' in sys.argv,'Explicit evaluation/GPU authorization required')
    validate_full_cpu_report(PREP/'EP_CONTROL_CPU_ACCEPTANCE.json')
    with exclusive_lock():return _frozen_main()
if __name__=='__main__':main()
