"""Materialize archived baseline and a separate modified top into a new directory."""
from pathlib import Path
import hashlib,zipfile,shutil,sys
P=Path(__file__).resolve().parent
def build(root):
    root.mkdir(parents=True,exist_ok=False)
    (root/'rtl').mkdir()
    f=P.parent.parent/'evidence.zip'
    assert hashlib.sha256(f.read_bytes()).hexdigest()=='a2ec422917ad41dc33c319e28127812180ae8f7e5a1fcf2c79f9b792077ce885'
    with zipfile.ZipFile(f) as z:
        for n in z.namelist():
            prefix='full/FP16-KMeans/replication/'
            if n.startswith(prefix):
                rel=n[len(prefix):]
                if rel.startswith('data/') or rel in ('experiment.py','python/golden_model.py'):
                    dest=root/rel
                    assert dest.resolve().is_relative_to(root.resolve())
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    if not n.endswith('/'):dest.write_bytes(z.read(n))
    shutil.copyfile(P/'rtl_check.py',root/'rtl_check.py')
    for n in ['argmin_unit','fp16_cmp','fp16_mul','fp16_addsub','dist_unit','accum_update','kmeans_top']:
        src=(P if n in ('accum_update','kmeans_top') else P.parents[2]/'rtl')/(n+'.v')
        shutil.copyfile(src,root/'rtl'/src.name)
    src=(P/'kmeans_top.v').read_text(encoding='utf8')
    def change(old,new):
        nonlocal src
        assert src.count(old)==1,old
        src=src.replace(old,new)
    change('module kmeans_top #(','module study_top #(parameter MODE=1,')
    change('parameter ACC_W = 41 + $clog2(NUM_POINTS)','parameter ACC_W = 37')
    change('input  wire                              start,','input wire start, input wire allow_response,')
    a=src.index('    dist_parallel #(');b=src.index('    //',src.index('    ) u_argmin (',a))
    src=src[:a]+"""
    wire pending,request;
    generate if(MODE==0) begin: reference
      dist_parallel #(.K(K),.DIM(DIM)) serial(current_point,centroid,distance);
    end else begin: paired
      balanced #(DIM,K) tree(current_point,centroid,distance);
    end endgenerate
    retry_select #(DIM,K,LABEL_W,MODE) selector(clk,rst,state==ASSIGN,allow_response,
        current_point,centroid,distance,label,min_dist,accum_en,request,pending);
""" +src[b:]
    change('assign accum_en    = (state == ASSIGN);','// Only the selector can commit.')
    change('ASSIGN: begin','ASSIGN: if(accum_en) begin')
    (root/'study_top.sv').write_text(src,encoding='utf8')
    shutil.copyfile(P/'retry.sv',root/'retry.sv')
    files=sorted(f for f in root.rglob('*') if f.is_file())
    (root/'inputs.sha256').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.relative_to(root).as_posix()+'\n' for f in files))
if __name__=='__main__':build(Path(sys.argv[1]))
