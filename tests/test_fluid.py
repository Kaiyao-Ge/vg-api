"""The oracle uses Python doubles, (x,y) coordinates and fresh fields at each stage."""
from array import array
import math
import os
from pathlib import Path
import struct
import tempfile
import unittest

import demo
from .test_app import BACKENDS, build, run

FLUID = demo.EXAMPLES / "fluid"
STROKES = [(.23,.36,120,45,.05,.65,1.4), (.76,.65,-110,-50,1.5,.08,.32),
           (.57,.23,-28,100,1.2,.6,.02)]


def reference(h=24, dh=48, count=4, viscosity=0):
    w, dw = round(h*4/3), round(dh*4/3)
    cells = [(x,y) for y in range(h) for x in range(w)]
    pixels = [(x,y) for y in range(dh) for x in range(dw)]
    u, v, p = ({i: 0. for i in cells} for _ in range(3))
    dye = [{i: 0. for i in pixels} for _ in range(3)]

    def clamp(x, size):
        return max(0, min(x, size-1))

    def near(a, i):
        x, y = i
        return (a[clamp(x-1,w),y], a[clamp(x+1,w),y],
                a[x,clamp(y-1,h)], a[x,clamp(y+1,h)])

    def gather(a, x, y, width=w, height=h):
        j, k = math.floor(x), math.floor(y)
        return sum((1-abs(s-x))*(1-abs(t-y))*a[clamp(s,width),clamp(t,height)]
                   for s in (j,j+1) for t in (k,k+1))

    for n in range(count):
        if n < len(STROKES):
            cx, cy, dx, dy, *color = STROKES[n]
            for a, size, scale in zip([u,v,*dye], [(w,h)]*2 + [(dw,dh)]*3, [dx,dy,*color]):
                for x,y in a:
                    r2 = (((x+.5)/size[0]-cx)*4/3)**2 + ((y+.5)/size[1]-cy)**2
                    a[x,y] += scale * math.exp(-300*r2)
        if viscosity:
            u, v = [{i: a[i] + viscosity*.01*(sum(near(a,i))-4*a[i]) for i in cells}
                    for a in (u,v)]
        curl = {}
        for i in cells:
            l,r,_,_ = near(v,i)
            _,_,b,t = near(u,i)
            curl[i] = (r-l-t+b)/2
        for i in cells:
            l,r,b,t = map(abs,near(curl,i))
            fx, fy = (t-b)/2, (l-r)/2
            force = curl[i]/2/(math.hypot(fx,fy)+.0001)
            u[i] = max(-1000,min(1000,u[i]+fx*force))
            v[i] = max(-1000,min(1000,v[i]+fy*force))
        div = {}
        for x,y in cells:
            div[x,y] = (u.get((x+1,y),-u[x,y])-u.get((x-1,y),-u[x,y])
                        +v.get((x,y+1),-v[x,y])-v.get((x,y-1),-v[x,y])) / 2
        p = {i: .8*p[i] for i in cells}
        for _ in range(20):
            p = {i: (sum(near(p,i))-div[i])/4 for i in cells}
        for i in cells:
            l,r,b,t = near(p,i)
            u[i] -= r-l
            v[i] -= t-b
        u, v = [{(x,y): gather(a,x-u[x,y]/60,y-v[x,y]/60)/(1+.2/60) for x,y in cells}
                for a in (u,v)]
        result = [{}, {}, {}]
        for x,y in pixels:
            pos = ((x+.5)*w/dw-.5, (y+.5)*h/dh-.5)
            sx = x-gather(u,*pos)*dw/w/60
            sy = y-gather(v,*pos)*dh/h/60
            for a, b in zip(dye,result):
                b[x,y] = gather(a,sx,sy,dw,dh)/(1+1/60)
        dye = result
        yield ([a[i] for i in cells for a in (u,v)], [p[i] for i in cells],
               [a[i] for i in pixels for a in dye])


def fields(path):
    data = array("f", path.read_bytes())
    tag, version, w, h, dw, dh, step, nu = data[:8]
    if (tag,version) != (1401,1) or len(data) != 8+4*w*h+3*dw*dh:
        raise ValueError("Invalid snapshot")
    grid = data[8:8+int(w*h)*4]
    return [x for i,x in enumerate(grid) if i%4<2], grid[2::4], data[8+len(grid):]


def error(actual, expected):
    if len(actual) != len(expected):
        raise ValueError("Mismatched field lengths")
    delta = [x-y for x,y in zip(actual,expected)]
    return max(map(abs,delta)), math.sqrt(sum(x*x for x in delta)/max(1e-30,sum(x*x for x in expected)))


class FluidTest(unittest.TestCase):
    def test_evolution_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            samples = list(reference())
            viscous = list(reference(12,24,2,8))[-1]
            for target in BACKENDS:
                with self.subTest(target=target):
                    root = Path(tmp)/target
                    exe = build(root, FLUID/"main.vg", target)
                    first = (build(root/"original", FLUID/"first/main.vg", target)
                             if os.environ.get("VG_TEST_ALL_FRAMES") else None)
                    state, record, resumed = (root/name for name in ("state","record","resumed"))

                    def simulate(*args, fail=None):
                        r = run(exe,target,*args)
                        if fail:
                            self.assertNotEqual(r.returncode,0)
                            self.assertIn(fail,r.stderr)
                        else:
                            self.assertEqual(r.returncode,0,r.stderr)
                            self.assertNotRegex(r.stdout+r.stderr,"VUID-|SYNC-HAZARD|Validation Error")

                    def compare(ref):
                        for a,b in zip(fields(state),ref):
                            peak, relative = error(a,b)
                            self.assertLess(peak,0.001)
                            self.assertLess(relative,0.0001)

                    for i,ref in enumerate(samples,1):
                        simulate("--size","24","--dye","48","--frames",str(i),"--save",state)
                        compare(ref)
                        if first:
                            r = run(first,target,"24","48",str(i),resumed)
                            self.assertEqual(r.returncode,0,r.stderr)
                            self.assertEqual(state.read_bytes(),resumed.read_bytes())
                    simulate("--size","12","--dye","24","--viscosity","8","--frames","2","--save",state)
                    compare(viscous)
                    mask = root/"mask.png"
                    demo.save_png(mask,16,12,b"".join(bytes([255 if x==8 else 0]*3+[255])
                                                       for y in range(12) for x in range(16)))
                    start = ["--size","12","--dye","24","--mask",mask,"--viscosity","4"]
                    simulate(*start,"--frames","8","--save",state,"--record",record)
                    simulate(*start,"--frames","3","--save",resumed,"--replay",record)
                    simulate("--load",resumed,"--frames","5","--save",resumed,"--replay",record)
                    self.assertEqual(state.read_bytes(),resumed.read_bytes())
                    values = array("f",state.read_bytes())
                    for j in range(12):
                        i = 8+4*(j*16+8)
                        self.assertEqual(list(values[i:i+4]),[0.,0.,0.,1.])
                    simulate("--size","100000","--frames","1",fail="budget")
                    simulate(*start,"--frames","9","--replay",record,fail="replay")
                    # Apply a varying brush and viscosity, including a narrower dye grid.
                    record.write_bytes(b"".join(struct.pack("<9f",i,i+1,.25,.3,10-i,3,.1,.3,.4)
                                                for i in range(5)))
                    simulate("--size","12","--dye","6","--replay",record,"--save",resumed)
                    self.assertEqual(struct.unpack_from("<2f",resumed.read_bytes(),24),(5.,5.))
                    self.assertGreater(sum(fields(resumed)[2]),0.)
                    simulate("--quiet","--size","8","--dye","8","--frames","1","--save",resumed)
                    simulate("--load",resumed,"--frames","2","--save",resumed)
                    self.assertFalse(any(any(a) for a in fields(resumed)))
                    values[11] = 2
                    resumed.write_bytes(values.tobytes())
                    simulate("--load",resumed,"--frames","1",fail="Invalid checkpoint fields")
                    for data in [bytes(4),state.read_bytes()[:-4],struct.pack("<f",float("inf"))]:
                        resumed.write_bytes(data)
                        simulate("--load",resumed,"--frames","1",fail="E0301")
