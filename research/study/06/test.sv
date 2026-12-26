module fpcheck #(parameter D=4);
 reg [64*D+192-1:0] mem[0:47];
 reg [64*D-1:0] x;
 wire [191:0] result;
 wire [1:0] winner;
 integer i;
 rerank #(D,3,2) dut(x[16*D-1:0],x[64*D-1:16*D],winner,result);
 initial begin
   $readmemh($sformatf("fp%0d.mem",D),mem);
   for(i=0;i<48;i=i+1) begin
     x=mem[i][64*D-1:0];#2;
     if(result!==mem[i][64*D+:192]) $fatal(1,"FP32 D=%d row=%d got=%h expected=%h",D,i,result,mem[i][64*D+:192]);
   end
   $display("FP32 PASS D=%d",D);$finish;
 end
endmodule

module check #(parameter D=2,ITERS=3,N=256,MODE=1,SSE=1,EARLY=0,PASSES=3,REQ=0);
 reg clk=0,rst=1,start=0,allow=0;
 always #5 clk=~clk;
 wire done;
 wire [2:0] state;
 wire [48*D-1:0] centers;
 wire [63:0] sse;
 wire [2*N-1:0] labels;
 wire [$clog2(ITERS+1)-1:0] used;
 reg [300+120*D-1:0] gold[0:N*PASSES-1];
 reg [48*D-1:0] means[0:PASSES-1];
 integer total=0,p=0,i=0,ticks=0,asks=0,a,j;
 reg outstanding=0;
 study_top #(.MODE(MODE),.NUM_POINTS(N),.ACC_W(37),.SSE_EN(SSE),.DIM(D),.ITERATIONS(ITERS),
 .EARLY_STOP(EARLY),.POINTS_FILE("x.mem"),.CENTROIDS_FILE("c.mem")) dut(
 .clk(clk),.rst(rst),.start(start),.allow_response(allow),.done(done),.state(state),
 .labels_out(labels),.centroids_out(centers),.iterations_used(used),.sse(sse));
 initial begin
   $readmemh("gold.mem",gold);$readmemh("means.mem",means);
   $dumpfile("check.vcd");$dumpvars(1,check);
   repeat(2) @(negedge clk);
   if(dut.pending!==0 || sse!==0) $fatal(1,"reset");
   rst=0;start=1;@(negedge clk);start=0;
   while(!done && ticks<20000) begin
     // Observe stable control at falling edge and check effects after the rising edge.
     ticks=ticks+1;
     if(state==1) begin
       if(dut.point_index!==i || dut.pending!==outstanding) $fatal(1,"index/hold %d",total);
       if(dut.request) begin
         if(outstanding || dut.accum_en || !gold[total][2]) $fatal(1,"request %d",total);
         outstanding=1;asks=asks+1;
       end
       if(dut.accum_en) begin
         if(gold[total][2]!==outstanding || dut.label!==gold[total][1:0]) $fatal(1,"selection %d",total);
         if(outstanding && (!allow || dut.selector.wide!==gold[total][108+120*D+:192])) $fatal(1,"FP32 response %d",total);
         outstanding=0;
         @(posedge clk);#1;
         if(labels[2*i+:2]!==gold[total][1:0] || sse!==gold[total][71:8]) $fatal(1,"commit %d",total);
         for(j=0;j<3;j=j+1) if(dut.u_accum_update.count_mem[j]!==gold[total][72+12*j+:12]) $fatal(1,"count %d",total);
         for(a=0;a<3*D;a=a+1) if(dut.u_accum_update.sum_mem[a]!==gold[total][108+40*a+:37]) $fatal(1,"prefix %d %d",total,a);
         total=total+1;i=i+1;
       end
     end else if(state==2) begin
       if(i!=N || outstanding || dut.pending || dut.accum_en) $fatal(1,"early UPDATE");
       @(posedge clk);#1;
       if(centers!==means[p]) $fatal(1,"centroid %d actual %h expected %h",p,centers,means[p]);
       p=p+1;i=0;
     end
     @(negedge clk);allow=(ticks%4==0);#1;
   end
   if(done!==1 || used!==PASSES || total!=N*PASSES || p!=PASSES || asks!=REQ || outstanding) $fatal(1,"done/count mismatch");
   $display("PASS D=%0d mode=%0d N=%0d commits=%0d requests=%0d clocks=%0d",D,MODE,N,total,asks,ticks);$finish;
 end
endmodule
