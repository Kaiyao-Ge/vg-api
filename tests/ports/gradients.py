"""Compare the VG scalar engine, an SGD step and one layer of ready edges."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import types

import numpy as np

from upstream import WORK, read

# Only the SHA-256-checked upstream modules are evaluated, without installing
# micrograd or torch. Run the Value side of each original test, skipping PyTorch.
engine = types.ModuleType("micrograd.engine")
sys.modules[engine.__name__] = engine
exec(read("engine.py"), engine.__dict__)
nn = types.ModuleType("micrograd.nn")
exec(read("nn.py"), nn.__dict__)
Value = engine.Value


def expressions():
    import textwrap
    tests = read("test_engine.py")
    def run(start, stop):
        code = tests.split("def "+start+"():",1)[1].split(stop,1)[0]
        scope = {"Value":Value}
        exec(textwrap.dedent(code),scope)
        return scope
    a = run("test_sanity_check","xmg, ymg")
    b = run("test_more_ops","amg, bmg")
    dx = a["x"].grad
    return [a["y"].data,dx,0,b["g"].data,b["a"].grad,b["b"].grad,dx,-60,0,dx]


def train(weights, rows, rounds):
    net = nn.MLP(2,[(len(weights)-1)//4,1])
    params = net.parameters()
    for p, w in zip(params,weights,strict=True):
        p.data = float(w)
    data = rows.tolist()
    def loss():
        return sum((net([x,y])-z)**2 for x,y,z in data)
    samples = []
    for i in range(rounds+1):
        start = time.perf_counter_ns()
        net.zero_grad()
        before = loss()
        before.backward()
        elapsed = (time.perf_counter_ns()-start)/1000
        if i:
            samples.append(elapsed)
    grads = np.array([p.grad for p in params])
    for p in params:
        p.data -= .0625*p.grad
    return [before.data,loss().data], grads, [p.data for p in params], samples


def differences(weights, rows):
    # Independent central differences, no autograd or shared gradient rules.
    batch = rows.astype(float)
    def loss(w):
        width = (len(w)-1)//4
        hidden = w[:3*width].reshape(width,3)
        scores = batch[:,:2] @ hidden[:,:2].T + hidden[:,2]
        assert np.min(abs(scores)) > 1e-4
        pred = np.maximum(scores,0) @ w[len(hidden)*3:-1] + w[-1]
        return sum((pred-batch[:,2])**2)
    eps = 1e-5
    return np.array([(loss(weights+d)-loss(weights-d))/(2*eps) for d in eps*np.eye(len(weights))])


def run(target, path, op, rounds=0):
    exe = WORK/target/"graphs"/("graphs.exe" if os.name=="nt" else "graphs")
    opts = ["--device",os.environ.get("VG_TEST_VULKAN","RTX")] if target=="vulkan" else []
    proc = subprocess.run([exe,*opts,op,path,str(rounds)],stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT,text=True,timeout=90)
    if re.search("VUID-|SYNC-HAZARD|Validation Error",proc.stdout):
        raise RuntimeError(proc.stdout)
    if op=="full":
        assert proc.returncode and "Tape full at node 2" in proc.stdout and "in push()" in proc.stdout
        return
    if proc.returncode:
        raise RuntimeError(proc.stdout)
    samples = [int(s) for s in proc.stdout.splitlines() if re.fullmatch("[0-9]+",s)]
    assert len(samples)==rounds,proc.stdout
    result = np.fromfile(path+".out","<f4")
    Path(path+".out").unlink()
    return result,samples


def latency(times):
    return "median/p95 us="+"/".join(f"{v:.2f}" for v in np.percentile(times,[50,95])) if times else ""


def check(path, args):
    for t in args.targets:
        run(t,path,"full")
        actual,_ = run(t,path,"expressions")
        expected = expressions()
        np.testing.assert_allclose(actual,expected,rtol=2e-6,atol=1e-6)
        print(t,"two upstream expressions, detached nodes, separate graphs and reseed passed",
              "max abs",max(abs(actual-expected)),flush=True)

    batch = np.array([[1,.5,1],[-1,.25,-1]],dtype="<f4")
    cases = [np.array([.5,-.25,.125,-.5,.75,.25,.5,-.5,.125],dtype="<f4"),
             np.array([.3,.4,-.12,.2,-.6,.49,.77,.81,.13,-.25,.53,.75,.11],dtype="<f4")]
    for w in cases:
        w.tofile(path+".a")
        batch.tofile(path+".b")
        losses,grads,params,ts = train(w,batch,args.rounds)
        diff = differences(w,batch)
        np.testing.assert_allclose(grads,diff,rtol=1e-7,atol=1e-8)
        assert losses[1]<losses[0]
        print("micrograd",len(w),"params",losses,"finite difference peak",max(abs(grads-diff)),latency(ts))
        for t in args.targets:
            observed,times = run(t,path,"train",args.rounds)
            actual = np.fromfile(path+".grads","<f4")
            updated = np.fromfile(path+".params","<f4")
            for a,b in ((actual,grads),(updated,params),(observed,losses)):
                np.testing.assert_allclose(a,b,rtol=2e-6,atol=1e-6)
            print(t,len(w),"grad peak",max(abs(actual-grads)),"param peak",
                  max(abs(updated-params)),"loss",observed,latency(times),flush=True)

    for name,keys in (("unique",np.arange(256)),("one",np.full(256,7)),("hot",np.arange(256)%5)):
        delta = ((np.arange(len(keys))*7)%17-8)/8
        np.column_stack((keys,delta)).astype("<f4").tofile(path+".a")
        counts = np.bincount(keys,minlength=256)
        sums = np.bincount(keys,weights=delta,minlength=256)
        parents = [Value((i+1)/256) for i in range(256)]
        sum(parents[k]*float(d) for k,d in zip(keys,delta)).backward()
        np.testing.assert_array_equal(sums,[p.grad for p in parents])
        for t in args.targets:
            out,_ = run(t,path,"edges")
            np.testing.assert_array_equal(out,np.concatenate([counts,sums,sums]))
            print(t,name,"counts + weighted + backward equal for all 256 keys",flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("targets",nargs="+",choices=("cpu-ref","vulkan","cuda","native","native-cuda"))
    cli.add_argument("--rounds",type=int,default=0)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        check(str(Path(tmp)/"case"),args)
