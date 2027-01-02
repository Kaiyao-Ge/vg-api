"""Optional upstream check. Use a local checkout and a disposable headless browser profile."""
import argparse
from array import array
import base64
import hashlib
import html
import json
from pathlib import Path
import re
import statistics
import subprocess
import tempfile

from .test_fluid import fields, error, reference

REV = "a2d292931f19d9b3b9f564e23e6c32729d2121c3"
SHA256 = "291d86de38ea23b8fb63d1879afeea77e9a4556900bbd67e13bc1d5ea007ce4e"

# Keep the original GLSL, framebuffer code, splat and step. Replace only the
# interactive driver so that no GUI, network or random initial state is needed.
PAGE = """<!doctype html><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<canvas style="width:640px;height:480px"></canvas><pre id="result"></pre>
<script>
window.onerror=(e,u,l)=>document.getElementById("result").textContent=JSON.stringify({error:e+" "+l});
const ga=()=>{};
</script><script>'use strict';
"""
DRIVER = """
function tick(i) {
  const k=i%54;
  if(k==0) splat(.23,.36,120,45,{r:.05,g:.65,b:1.4});
  if(k==1) splat(.76,.65,-110,-50,{r:1.5,g:.08,b:.32});
  if(k==2) splat(.57,.23,-28,100,{r:1.2,g:.6,b:.02});
  if(k==18) splat(.27,.71,80,-80,{r:.42,g:.07,b:1.35});
  if(k==36) splat(.74,.28,-76,90,{r:.01,g:1,b:.73});
  step(1/60);
}
function read(field,one=false) {
  const w=one?1:field.width,h=one?1:field.height;
  const values=new Float32Array(w*h*4);
  gl.bindFramebuffer(gl.FRAMEBUFFER,field.fbo);
  gl.readPixels(0,0,w,h,gl.RGBA,gl.FLOAT,values);
  const err=gl.getError();
  if(err) throw Error("WebGL readback failed "+err);
  const u=new Uint8Array(values.buffer);
  let s="";
  for(let j=0;j<u.length;j+=8192) s+=String.fromCharCode(...u.subarray(j,j+8192));
  return btoa(s);
}
const marker=gl.getExtension("WEBGL_debug_renderer_info");
const result={renderer:gl.getParameter(marker?marker.UNMASKED_RENDERER_WEBGL:gl.RENDERER),
              linear:!!ext.supportLinearFiltering, frames:[], ms:[]};
for(let i=0;i<4;i++){
  tick(i);
  result.frames.push([read(velocity.read),read(pressure.read),read(dye.read)]);
}
velocity=pressure=dye=null;
config.SIM_RESOLUTION=96;
config.DYE_RESOLUTION=384;
initFramebuffers();
for(let k=0;k<10;k++){
  const start=performance.now();
  for(let i=0;i<108;i++) tick(i);
  read(dye.read,true);
  if(k) result.ms.push((performance.now()-start)/108);
}
document.getElementById('result').textContent=JSON.stringify(result);
for(const s of [...document.scripts])s.remove();
</script>"""


def upstream(repo, browser, root):
    source = (repo/"script.js").read_text(encoding="utf8")
    if hashlib.sha256(source.encode()).hexdigest() != SHA256:
        raise ValueError(f"Use unmodified upstream script.js at {REV}")
    code = source[source.index("const canvas ="):]
    code = code.replace("\nstartGUI();", "").replace("\nupdate();", "")
    code = code.replace("let ditheringTexture = createTextureAsync('LDR_LLL1_0.png');", "")
    code = code.replace("multipleSplats(parseInt(Math.random() * 20) + 5);", "")
    code = code.replace("\nupdateKeywords();", """
Object.assign(config,{SIM_RESOLUTION:24,DYE_RESOLUTION:48,SHADING:false,BLOOM:false,SUNRAYS:false});
updateKeywords();""")
    path = root/"test.html"
    path.write_text(PAGE + code + DRIVER, encoding="utf8")
    out = subprocess.check_output([browser, "--headless", "--disable-background-networking",
                                   "--no-first-run", "--no-default-browser-check",
                                   "--user-data-dir="+str(root/"profile"), "--dump-dom", path.as_uri()],
                                  timeout=90, stderr=subprocess.PIPE).decode("utf8")
    match = re.search('<pre id="result">(.+?)</pre>', out, re.S)
    if not match:
        raise RuntimeError("Missing browser result. Check WebGL 2 and float render target support.")
    result = json.loads(html.unescape(match[1]))
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


def run(args, root):
    result = upstream(args.upstream, args.browser, root)
    print(result["renderer"], "linear", result["linear"])
    command = [args.exe, "--device", args.device]
    snapshot = root/"snapshot.bin"
    for n, (data, oracle) in enumerate(zip(result["frames"], reference()), 1):
        vel, pressure, dye = [array("f", base64.b64decode(s)) for s in data]
        original = [[v for i,v in enumerate(vel) if i%4<2], pressure[::4],
                    [v for i,v in enumerate(dye) if i%4<3]]
        subprocess.run([*command,"--size","24","--dye","48","--frames",str(n),"--save",snapshot], stdout=subprocess.DEVNULL, check=True)
        vg = fields(snapshot)
        for field, a, b, ref in zip(("velocity","pressure","dye"), vg, original, oracle):
            print(n, field, "VG vs WebGL", error(a,b), "VG vs Python", error(a,ref))
    times = []
    for k in range(10):
        log = subprocess.run([*command,"--frames","108"], check=True, text=True, capture_output=True).stderr
        if k:
            times.append(int(re.search(r"program_us=(\d+)",log)[1])/108000)
    for name, group in [("WebGL",result["ms"]),("VG",times)]:
        print(name, "ms/step, median", statistics.median(group), "samples", group)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("browser", type=Path)
    parser.add_argument("exe", type=Path, help="Vulkan executable built from examples/simulation/fluid/main.vg")
    parser.add_argument("--device",default="RTX")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        run(parser.parse_args(), Path(tmp).resolve())
