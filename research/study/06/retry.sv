// Bounded FP32 operations on the exact Q24 and Q48 lattices.
// One transaction at a time. No FMA. Designed for correctness, not area.
module rerank #(parameter D=2,K=3,W=2)(
 input wire [16*D-1:0] point, input wire [16*D*K-1:0] centers,
 output reg [W-1:0] winner,output reg [64*K-1:0] values);
 function automatic signed [63:0] decode(input [15:0] x);
   reg signed [63:0] a;
   begin
     a=x[14:10]==0 ? 0 : ((64'd1024+x[9:0])<<(x[14:10]-1));
     decode=x[15] ? -a : a;
   end
 endfunction
 function automatic [63:0] rn(input [63:0] x);
   integer b,s;
   reg [63:0] z,rem,mid;
   begin
     s=0;
     for(b=24;b<64;b=b+1) if(x[b]) s=b-23;
     z=x>>s; rem=x-(z<<s); mid=(64'd1<<s)>>1;
     if(s>0 && (rem>mid || (rem==mid && z[0]))) z=z+1;
     rn=z<<s;
   end
 endfunction
 integer k,i;
 reg signed [63:0] delta;
 reg [63:0] a,q[0:D-1],lane[0:7],dist32,best;
 always @* begin
   winner=0;best=64'hffffffffffffffff;values=0;
   for(k=0;k<K;k=k+1) begin
     for(i=0;i<D;i=i+1) begin
       delta=decode(point[i*16+:16])-decode(centers[(k*D+i)*16+:16]);
       a=rn(delta[63] ? -delta : delta);
       q[i]=rn(a*a);
     end
     for(i=0;i<8;i=i+1) lane[i]=0;
     for(i=0;i<8*(D/8);i=i+1) lane[i%8]=rn(lane[i%8]+q[i]);
     dist32=rn(rn(rn(lane[0]+lane[1])+rn(lane[2]+lane[3]))+
               rn(rn(lane[4]+lane[5])+rn(lane[6]+lane[7])));
     for(i=8*(D/8);i<D;i=i+1) dist32=rn(dist32+q[i]);
     values[k*64+:64]=dist32;
     if(dist32<best) begin best=dist32;winner=k;end
   end
 end
endmodule

module balanced #(parameter D=2,K=3,LEAVES=1<<$clog2(D))(
 input wire [D*16-1:0] point,input wire [K*D*16-1:0] centers,output wire [K*16-1:0] distances);
 genvar j,i;
 generate for(j=0;j<K;j=j+1) begin: bank
   wire [15:0] node [1:2*LEAVES-1];
   for(i=0;i<LEAVES;i=i+1) begin: leaf
     if(i<D) begin
       wire [15:0] delta;
       fp16_addsub sub(point[i*16+:16],centers[(j*D+i)*16+:16],1'b1,delta);
       fp16_mul square(delta,delta,node[LEAVES+i]);
     end else assign node[LEAVES+i]=0;
   end
   for(i=1;i<LEAVES;i=i+1) begin: reduce
     fp16_addsub plus(node[2*i],node[2*i+1],1'b0,node[i]);
   end
   assign distances[j*16+:16]=node[1];
 end endgenerate
endmodule

module retry_select #(parameter D=2,K=3,W=2,MODE=1)(
 input wire clk,rst,active,allow_response,
 input wire [D*16-1:0] point,input wire [K*D*16-1:0] centers,
 input wire [K*16-1:0] distance,
 output wire [W-1:0] label,output wire [15:0] selected,
 output wire fire,request,output reg pending);
 integer k;
 reg [15:0] first,second,v;
 reg [W-1:0] low;
 always @* begin
   first=16'hffff;second=16'hffff;low=0;
   for(k=0;k<K;k=k+1) begin
     v=distance[k*16+:16];
     if(v<first) begin second=first;first=v;low=k;end
     else if(v<second) second=v;
   end
 end
 wire retry=(MODE==2) || (MODE==1 && K>1 && (second-first<=16'd2));
 assign request=active && !pending && retry && !rst;
 assign fire=active && !rst && (pending ? allow_response : !retry);
 reg [16*D-1:0] saved_point;
 reg [16*D*K-1:0] saved_centers;
 wire [W-1:0] high;
 wire [K*64-1:0] wide;
 rerank #(D,K,W) unit(saved_point,saved_centers,high,wide);
 assign label=pending ? high : low;
 // SSE diagnostic records the half distance of the committed cluster.
 assign selected=distance[label*16+:16];
 always @(posedge clk) begin
   if(rst) begin pending<=0;saved_point<=0;saved_centers<=0;end
   else if(request) begin saved_point<=point;saved_centers<=centers;pending<=1;end
   else if(fire) pending<=0;
 end
endmodule
