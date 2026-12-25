# Usage from 07: vivado -mode batch -source route.tcl -tclargs fresh
set base [file normalize [lindex $argv 0]]
set part xc7z020clg400-1
set failed 0
foreach d {13 64} {
  foreach mode {0 1 2} {
    set out [file join $base reports d${d}_m${mode}]
    if {[file exists $out]} {error "Refusing to overwrite $out"}
    file mkdir $out
    set result [open [file join $out status.txt] w]
    puts $result "[version -short] part=$part period=10 D=$d MODE=$mode"
    if {[catch {
      create_project -in_memory -part $part
      set cwd0 [pwd]
      cd $out
      file mkdir data
      file copy [file join $base d$d points.mem] data/points.mem
      file copy [file join $base d$d init_centroids.mem] data/init_centroids.mem
      read_verilog [glob [file join $base rtl *.v]]
      read_verilog -sv [list [file join $base retry.sv] [file join $base study_top.sv]]
      synth_design -top study_top -mode out_of_context -part $part -generic NUM_POINTS=192 -generic DIM=$d -generic K=3 -generic MODE=$mode -generic ACC_W=37 -generic ITERATIONS=5 -generic SSE_EN=0 -generic EARLY_STOP=0
      create_clock -name core -period 10.000 [get_ports clk]
      set_input_delay -clock core 1 [get_ports {rst start allow_response}]
      set_output_delay -clock core 1 [all_outputs]
      report_utilization -hierarchical -file [file join $out post_synth.rpt]
      opt_design
      place_design
      route_design
      report_route_status -file [file join $out routing.rpt]
      report_utilization -hierarchical -file [file join $out utilization.rpt]
      report_timing_summary -report_unconstrained -file [file join $out timing.rpt]
      report_drc -file [file join $out drc.rpt]
      write_checkpoint [file join $out routed.dcp]
      puts $result "Reports generated. Review route status, unconstrained endpoints and slack."
    } err]} {
      puts $result "FAILED $err"
      incr failed
    }
    close $result
    catch {close_project}
    if {[info exists cwd0]} {cd $cwd0}
  }
}
if {$failed} {error "Failed configurations: $failed"}
