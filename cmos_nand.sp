* 2-Input CMOS NAND Gate Transient & Delay Characterization
.option temp=27

* Supply and Input Pulse Sources (1.8V nominal)
Vdd vdd 0 DC 1.8
Va  in_a 0 PULSE(0 1.8 2n 0.1n 0.1n 10n 20n)
Vb  in_b 0 PULSE(0 1.8 4n 0.1n 0.1n 20n 40n)

* Pull-Up Network (PMOS in Parallel)
Mp1 out in_a vdd vdd PMOS_MOD W=2u L=0.18u
Mp2 out in_b vdd vdd PMOS_MOD W=2u L=0.18u

* Pull-Down Network (NMOS in Series)
Mn1 out  in_a mid 0 NMOS_MOD W=1u L=0.18u
Mn2 mid  in_b 0   0 NMOS_MOD W=1u L=0.18u

* Load Capacitance
Cload out 0 50fF

* Basic Level-1 MOSFET Models
.model NMOS_MOD NMOS (LEVEL=1 VTO=0.4 KP=120u LAMBDA=0.02)
.model PMOS_MOD PMOS (LEVEL=1 VTO=-0.4 KP=50u LAMBDA=0.02)

* Transient Simulation
.tran 0.05n 45n

* Timing & Power Measurements
.meas tran t_rise TRIG v(out) VAL=0.18 RISE=2 TARG v(out) VAL=1.62 RISE=2
.meas tran t_fall TRIG v(out) VAL=1.62 FALL=1 TARG v(out) VAL=0.18 FALL=1
.meas tran t_phl  TRIG v(in_b) VAL=0.9 RISE=1 TARG v(out) VAL=0.9 FALL=1
.meas tran t_plh  TRIG v(in_b) VAL=0.9 FALL=1 TARG v(out) VAL=0.9 RISE=2
.meas tran i_avg  AVG i(Vdd) FROM=0n TO=45n
.meas tran avg_pwr PARAM='-1.8 * i_avg'

* Truth Table Output Voltages (1.8V = Logic 1, 0V = Logic 0)
.meas tran out_00 FIND v(out) AT=1n
.meas tran out_10 FIND v(out) AT=3n
.meas tran out_11 FIND v(out) AT=8n
.meas tran out_01 FIND v(out) AT=16n

.control
run
plot v(in_a)+4 v(in_b)+2 v(out)
.endc
.end