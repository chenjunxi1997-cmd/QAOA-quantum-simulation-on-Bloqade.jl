"""Replay selected archive 9 controls and decisions in an isolated temporary copy."""
from audit import archives, read
from pathlib import Path
import tempfile,subprocess,sys,pandas as pd,os
with tempfile.TemporaryDirectory() as d:
    archives[9].extractall(d)
    for line in ['sh build.sh','check.py','audit.py','analysis9.py predict','analysis9.py clean','decisions.py','capped.py']:
        cmd=line.split()
        if cmd[0].endswith('.py'): cmd.insert(0,sys.executable)
        r=subprocess.run(cmd,cwd=d,capture_output=True,text=True,env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
        if r.returncode:
            print(r.stdout,r.stderr)
            r.check_returncode()
        if line in ('check.py','audit.py'):print(r.stdout.strip())
    for name in ['evaluated','clean_graph','performance','stress_flips','budget_graph','budget','hypotheses','cap_mean','cap_compare']:
        a=read(9,name);b=pd.read_csv(Path(d)/'data'/(name+'.csv'))
        pd.testing.assert_frame_equal(a,b,check_exact=False,atol=2e-12,rtol=2e-12)
        print(name,len(a),'OK')
    print(read(9,'hypotheses').to_string(index=False))

