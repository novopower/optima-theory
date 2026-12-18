import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from reference import solve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from optima_theory import LRPPiecewiseQuadratic, run_heavy_ball

js = """
import {starts,rates,run} from './math.ts'
const cases=starts.map((x,i)=>[i,x,rates[i],i===3?4/9:.85])
cases.push([2,starts[2],.125,.85],[2,starts[2],.16,.85])
console.log(JSON.stringify(cases.map(([s,x,a,b])=>[s,x,a,b,
    [0,1,2,3,4].map(i=>run(s,i,a,b))])))
"""
cases = json.loads(subprocess.check_output(['node','--input-type=module','-e',js]))
for scene, start, alpha, beta, paths in cases:
    for method, actual in enumerate(paths):
        ref = list(solve(scene, method, start, alpha, beta))
        np.testing.assert_allclose(actual, ref, rtol=1e-7, atol=1e-8,
                                   err_msg=f'{scene=} {method=} {alpha=}')
lrp = LRPPiecewiseQuadratic()
hb = run_heavy_ball(lrp.value, lrp.grad, np.array([3.3]), 1/9, 4/9, n_iter=60)
cycle = np.array(cases[3][-1][1])[:61, 0]
np.testing.assert_allclose(cycle, hb.xs[:,0], atol=1e-10)
np.testing.assert_allclose(sorted(cycle[-3:]), sorted(lrp.attracting_3cycle), atol=1e-8, rtol=0)
assert cases[4][-1][0][1][1] == -1.9
assert len(cases[5][-1][0]) < 36
print('30 trajectories verified; LRP:', cycle[-3:])
