"""Render the four-page audit brief and standalone numeric heatmaps. Requires PyMuPDF."""
import fitz,sys,math,csv,json
from pathlib import Path
def rgb(h):return tuple(int(h[j:j+2],16)/255 for j in (0,2,4))
ink='102A43';muted='415B70';teal='006C70';light='EAF5F5';slate='E9EFF4';orange='A14C19';white='FFFFFF'
doc=fitz.open()
def txt(x,y,s,n=10,color=ink,b=False,align='left',limit=None):
    font='hebo' if b else 'helv'
    w=fitz.get_text_length(str(s),fontname=font,fontsize=n)
    if limit and w>limit:n*=limit/w;w=limit
    left=x-(w/2 if align=='center' else w if align=='right' else 0)
    assert left>=0 and left+w<=621 and y<=797,(s,w)
    page.insert_text((left,y),str(s),fontsize=n,fontname=font,color=rgb(color))
def box(x,y,w,h,color):page.draw_rect((x,y,x+w,y+h),fill=rgb(color),color=None)
def line(y):box(38,y,544,.8,'C3D3DE')
def para(x,y,t,w=540,n=11,leading=16,color=muted):
    ln=''
    for word in t.split():
        nxt=(ln+' '+word).strip()
        if fitz.get_text_length(nxt,fontsize=n)>w:
            txt(x,y,ln,n,color);ln=word;y+=leading
        else:ln=nxt
    txt(x,y,ln,n,color);return y
def start(num,section,title,lead):
    global page
    page=doc.new_page(width=620,height=800)
    box(0,0,620,6,teal)
    txt(38,34,'FP16 K-MEANS    /    NUMERICAL STUDY                                       TASK 02     +     '+section,9,teal,True)
    txt(582,34,'25 DEC 2026',9,muted,True,'right')
    line(46);txt(38,82,title,24,ink,True,limit=540)
    y=para(38,109,lead,540,12,17);assert y<154
    line(755);txt(38,776,'DEVELOPMENT DATA     /     SOFTWARE ONLY',8,muted,True)
    txt(582,776,f'RESEARCH NOTE     /     0{num}    OF    04',8,teal,True,'right')
def table(y,columns,records,widths,h=26):
    assert sum(widths)==544
    for j,row in enumerate([columns]+records):
        top=y+h*j
        box(38,top,544,h,ink if not j else ('F0F5F8' if j%2 else 'FAFCFD'))
        left=38
        for k,(word,width) in enumerate(zip(row,widths,strict=True)):
            txt(left+9 if not k else left+width-9,top+h*.65,word,9.6,white if not j else ink,j==0 or k==0,'left' if not k else 'right',width-15)
            left+=width
def callout(y,label,body):
    box(38,y,544,75,light);box(38,y,3,75,teal);txt(52,y+20,label,11,teal,True)
    end=para(52,y+39,body,510,10.5,14);assert end<y+74
def title(y,s):txt(38,y,s,14,ink,True)
def show_source(s):txt(38,741,'Evidence    /    '+s,8,muted,False,limit=537)
def heat(x,y,panel,field,caption,high):
    txt(x,y,caption,11,ink,True)
    for j,s in enumerate(['1','0.5','0.125']):txt(x+70+74*j,y+21,s,9,muted,True,'center')
    for i,d in enumerate([4,13,32,64]):
        txt(x+25,y+47+30*i,str(d),10,muted,True,'right')
        for j,s in enumerate(['1','0.5','0.125']):
            val=float(cells[panel,d,s][field]);ratio=val/high
            fill=['EEF3F7','C8E8E8','89D1CD','379F9D','006B72','104B59'][0 if val==0 else min(5,1+int(ratio*4.7))]
            box(x+34+74*j,y+29+30*i,72,28,fill)
            txt(x+70+74*j,y+47+30*i,str(int(val)),11,white if ratio>=.43 else ink,True,'center')
if __name__=='__main__':
    res=Path(sys.argv[1])
    with (res/'cells.csv').open() as f:cells={(r['panel'],int(r['D']),r['spread']):r for r in csv.DictReader(f)}
    assert sum(int(v['vs_matched']) for k,v in cells.items() if k[0]=='primary')==76
    assert json.loads((res/'tree_misses.json').read_text())=={}
    start(1,'FINDINGS','Where the two-step rule breaks',
          'In 360 generated problems, the serial FP16 path missed 20 local decisions. Eighteen first changed winner during addition. Pairing adjacent terms before adding them removed all observed final differences when combined with the same retry rule.')
    title(176,'The same threshold, two addition orders')
    para(38,196,'Each method starts from identical sample IDs. The reference uses FP32 distances on every row with the same half-precision storage and fixed-point update. Both methods use five passes.',540,10.8,15)
    table(228,['Workload','Problems','Final labels','Serial errors','Tree errors'],[
        ['Primary grid','360','69,120','76','0'],['Normalized separation','360','69,120','129','0'],
        ['Five clusters','120','23,040','28','0'],['Historical stress','200','38,400','245','0']],[181,82,96,94,91])
    para(38,377,'Errors count final cluster indices differing from the matched FP32 run. The normalized panel reuses the primary random draws. The historical panel was already examined. Keep the denominators separate.',540,10,14)
    title(427,'The numerical cost of the change')
    table(441,['Primary grid','Serial','Balanced tree'],[
        ['Local FP16 vs FP32 ranking differences','289','158'],
        ['Rows selected for FP32 out of 345,600','1,121 (0.324%)','1,149 (0.332%)'],
        ['Local differences left after retry','20','0'],
        ['Final labels differing from continuous FP64','135','59']],[295,124,125],25)
    para(38,589,'A two-step retry recomputes all center distances when the smallest two nonnegative FP16 distance codes are at most two codes apart. The audit computes both paths, so selections describe the rule rather than measured hardware work.',540,10.8,15)
    callout(642,'Decision for Task 03','Carry the balanced tree forward as a comparison. It still made 158 local errors before retries, and 59 final labels differed from continuous FP64. No candidate was frozen or evaluated on independent confirmation data.')
    show_source('reduction.csv, reduction_check.csv, modes.csv, diagnostics.log')
    start(2,'CROSSED DESIGN','Dimension and overlap both matter',
        'Each cell contains 30 independent problems, 192 points per problem, three clusters and unit noise. Smaller center spread generally increases overlap. The effect of tighter centers was largest at high dimension in the primary grid.')
    title(175,'Final label differences from matched FP32')
    txt(38,194,'Rows show dimension. Columns show generating-center spread. Each cell covers 5,760 final labels.',10,muted)
    heat(38,219,'primary','vs_matched','Primary grid',55)
    heat(322,219,'normalized','vs_matched','Normalized separation',55)
    txt(38,389,'Darker shades indicate more errors. Both panels use the same color scale. Counts are printed in each cell.',9,muted)
    title(420,'What changes when separation is held fixed?')
    para(38,441,'For the paired panel, center clouds were recentered and rescaled to a root-mean-square pair distance of spread times the square root of 26. This fixes overall separation within each column while reusing noise, membership and starting IDs. It does not fix every pairwise distance or the initial centers.',540,10.8,15)
    table(506,['Primary contrast','Change (pp)','95% interval (pp)'],[
        ['64 vs 4 dimensions, averaged over spreads','+0.260','+0.069 to +0.515'],
        ['Spread 0.125 vs 1, averaged over dimensions','+0.313','+0.117 to +0.560'],
        ['Difference of corner effects','+0.712','+0.139 to +1.476']],[303,103,138],24)
    para(38,623,'The corner contrast subtracts the 4D spread effect from the 64D effect. It remained +0.538 percentage points after normalization (0.087 to 1.128). The largest normalized count moved to spread 0.5, so a monotonic overlap effect is not established.',540,10.5,14)
    para(38,681,'Intervals are descriptive percentiles from 10,000 whole-problem resamples within cells. Zero cells give no bootstrap variation. In the primary 64D, 0.125 cell, 6/30 problems accounted for 42 errors. Removing the largest contributor changes 0.729% to 0.431%.',540,10.5,14)
    show_source('cells.csv, contrasts.csv, problems.jsonl. pp = percentage points')
    start(3,'DECISION TRACE','A repair and a miss on the same problem',
        'Historical seed 4005 had 64 features and five centers. In pass 1 the retry caught the wrong winner. In pass 3 a wider code gap let another wrong decision pass through. Rows and centers use zero-based IDs.')
    for j,(name,head,expl) in enumerate([
        ('two_repaired','Pass 1   /   Row 63   /   Corrected','Addition reversed the ranking. The two smallest codes were 0x5957 and 0x5959. Their gap of two triggered recomputation, which restored center 1.'),
        ('two_missed','Pass 3   /   Row 43   /   Missed','Rounding the subtraction already reversed the ranking. Codes 0x55ea and 0x55ee were four steps apart. The rule accepted center 4. Exact arithmetic on the stored values favored center 1.')]):
        y=160+j*225;e=json.loads((res/(name+'.json')).read_text())
        title(y+9,head)
        data=[]
        for k,label in [('stored64','FP64 on stored coordinates'),('sub16','FP16 subtraction, wide square and sum'),('serial','FP16 serial distance'),('matched32','FP32 on stored coordinates')]:
            v=e['distances'][k];data.append([label,f'{v[1]:.6f}',f'{v[4]:.6f}',str(e['winners'][k])])
        table(y+22,['Distance calculation','Center 1','Center 4','Winner'],data,[253,104,104,83],23)
        para(38,y+156,expl,540,10.6,14)
    title(613,'One missed decision became four final differences')
    for j,n in enumerate([0,0,1,3,4]):
        x=38+j*109
        box(x,628,106,45,light if n==0 else 'FDEFE3')
        txt(x+53,644,'PASS '+str(j+1),8,muted,True,'center')
        txt(x+53,665,str(n),16,teal if n==0 else orange,True,'center')
    para(38,693,'Passes 4 and 5 had no further missed local decisions on this path. The changed centers propagated the earlier error. By contrast, seed 3586 returned to agreement by pass 3.',540,10.5,14)
    show_source('two_repaired.json, two_missed.json, trajectory.csv, trajectory_splits.csv. Winners compare all five centers.')
    start(4,'LIMITS','What the experiment isolates',
        'The audit changes one arithmetic stage at a time while retaining the stored centers. Separate full trajectories reveal how initial rounding and later centroid updates change the final partition.')
    title(153,'Where the two-step misses first appeared')
    heat(38,181,'primary','missed','Missed rankings per 28,800 rows',7)
    heat(322,181,'primary','affected','Affected problems out of 30',7)
    para(38,349,'Rows run from 4 to 64 dimensions. Columns show spread. Affected problems have at least one final difference. In the 32D cell with spread 1, both local misses disappeared by the final assignment.',540,10.5,14)
    title(398,'Arithmetic and trajectory checks')
    para(38,418,'Of 20 misses, 18 first reversed during serial addition and two during subtraction. Rounded squares and flushing did not first reverse a winner in these 20 cases. At fixed states a balanced tree repaired 201 of 289 raw ranking errors and introduced 70 others. The retry step still matters.',540,10.5,14)
    para(38,480,'Across the primary grid, input encoding changed 30 final labels compared with continuous FP64. Storing means in half precision changed 31 versus the encoded FP64 path. The reciprocal and subsequent FP32 ranking controls added zero final differences in their respective adjacent comparisons. These counts need not add.',540,10.5,14)
    title(552,'When extra precision cannot help')
    para(38,572,'At a peak of 128 the encoded samples remained distinct but their squared differences vanished. Retry fixed all three errors. At 8192 four nonzero samples became zero, leaving three errors even with every distance evaluated in FP32.',540,10.5,14)
    callout(631,'One decision for future implementation','At 64 dimensions the logical addition depth falls from 63 to 6 levels with 63 additions in either order. Routing, registers, retry stalls, timing and power were not measured. This result supports a numerical comparison only.')
    show_source('primary_misses.csv, stage_cells.csv, balanced_local.csv, outliers.csv, control_events.jsonl.gz')
    doc.save(res/'Task02-Report.pdf',deflate=True,garbage=4)
    with fitz.open(res/'Task02-Report.pdf') as out:
        assert len(out)==4
        for i,p in enumerate(out):
            assert len(p.get_text())>1000
            if i in (1,3):
                clip=fitz.Rect(27,150 if i==1 else 130,593,401 if i==1 else 385)
                p.get_pixmap(matrix=fitz.Matrix(2,2),clip=clip).save(res/('final_heatmap.png' if i==1 else 'miss_heatmap.png'))
        print('Verified 4 pages and exported both heatmap panels.')
