"""Generate self-checking SystemVerilog fixtures, then run with Icarus."""
from experiment import *
import subprocess, tempfile, shutil
def packed(a):
    return str(a.size*16)+"'h"+''.join(gm.fp16_hex(v) for v in a.flatten()[::-1])
def fixture(x,labels,k,w):
    n,d=x.shape
    c=np.vstack([mean(x[labels==j],'q',w) for j in range(k)])
    lines=['module check; reg clk=0,rst=1,en=0; always #5 clk=~clk;',
           f'reg [{16*d-1}:0] p; reg [{max(1,(k-1).bit_length())-1}:0] lab; wire [{16*d*k-1}:0] result;',
           f'accum_update #(.NUM_POINTS({n}),.K({k}),.DIM({d}),.ACC_W({w})) dut(',
           f".clk(clk),.rst(rst),.clear(1'b0),.accum_en(en),.point_in(p),.label_in(lab),.min_dist_in(16'd0),.old_centroids({16*d*k}'d0),.new_centroids(result));",
           'initial begin @(negedge clk); rst=0; en=1;']
    for a,l in zip(x,labels): lines.append(f'p={packed(a)}; lab={l}; @(negedge clk);')
    lines+=['en=0; #1;',f'if(result !== {packed(c)}) $fatal(1,"centroid mismatch %h",result);','$display("PASS"); $finish; end endmodule']
    return '\n'.join(lines)
def cases():
    base=read('points.mem')
    c,l,*_=run(base,[0,1,2],np.arange(32),'q',46)
    expected=sum(int(v)<<(2*i) for i,v in enumerate(l))
    for w in (46,64):
        yield 'system'+str(w),f"""module check; reg clk=0,rst=1,start=0; always #5 clk=~clk;
wire done; wire [95:0] c; wire [63:0] l;
kmeans_top #(.ACC_W({w})) dut(.clk(clk),.rst(rst),.start(start),.done(done),.centroids_out(c),.labels_out(l));
initial begin repeat(2) @(negedge clk);rst=0;start=1; @(negedge clk);start=0;
repeat(170) @(negedge clk);
if(done!==1'b1 || c!=={packed(c)} || l!==64'h{expected:x}) $fatal(1,"baseline mismatch %h %h",c,l);
$display("PASS");$finish;end endmodule"""
    for name,x in datasets():
        labels=np.arange(len(x))%3
        for w in (64,width(len(x)),width(len(x),abs(x).max())):
            for step in (1,-1):
                yield f'{name}_{w}_{step}',fixture(x[::step],labels[::step],3,w)
    for i,a in enumerate(itertools.permutations([65504.,2**-10,-65504.])):
        yield 'cancel'+str(i),fixture(np.array(a)[:,None],np.zeros(3,int),1,43)
if __name__=='__main__':
    allcases=list(cases())
    if '--generate' in sys.argv:
        target=ROOT/'fixtures'
        target.mkdir(exist_ok=True)
        for name,src in allcases: (target/(name+'.sv')).write_text(src)
        print(len(allcases),'testbenches generated only')
    else:
        if not all(shutil.which(t) for t in ('iverilog','vvp')): raise SystemExit('Install Icarus Verilog with vvp on PATH.')
        with tempfile.TemporaryDirectory() as tmp:
            tb=Path(tmp)/'check.sv'
            out=Path(tmp)/'sim'
            for name,src in allcases:
                tb.write_text(src)
                subprocess.run(['iverilog','-g2012','-s','check','-o',out,*sorted((ROOT/'rtl').glob('*.v')),tb],cwd=ROOT,check=True)
                subprocess.run(['vvp',out],cwd=ROOT,check=True,timeout=120)
                print(name,'passed')
