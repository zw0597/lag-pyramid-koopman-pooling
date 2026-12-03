#!/bin/bash
# Kinect benchmarks (MSR Action3D, Florence3D, UTKinect-Action3D) and the controlled study. Run from kinect/ after python build_data.py.
# The commands are independent and were executed in this order by a job queue (CPU, 2 threads each).
set -e
python build_data.py
python synth.py
python exp.py --data msr --dev --models pgcn+gap --tag dev_gap
python exp.py --data msr --dev --models psgcn+gap --tag dev_gap
python exp.py --data msr --dev --models pgcn+lkp --tag dev_h4sg0 --sg 0 --kw '{"heads":4}'
python exp.py --data msr --dev --models pgcn+lkp --tag dev_h4res --sg 0 --kw '{"heads":4,"res":true}'
python exp.py --data msr --dev --models psgcn+lkp --tag dev_h4sg0 --sg 0 --kw '{"heads":4}'
python exp.py --data msr --dev --models psgcn+lkp --tag dev_h4res --sg 0 --kw '{"heads":4,"res":true}'
python exp.py --data msr --dev --models pgcn+lkp --tag dev_h4det --sg 0.1 --kw '{"heads":4,"sg_detach":true}'
python exp.py --data florence --dev --models pgcn+gap --tag dev_gap
python exp.py --data florence --dev --models psgcn+gap --tag dev_gap
python exp.py --data florence --dev --models pgcn+lkp --tag dev_h4sg0 --sg 0 --kw '{"heads":4}'
python exp.py --data florence --dev --models pgcn+lkp --tag dev_h4res --sg 0 --kw '{"heads":4,"res":true}'
python exp.py --data florence --dev --models psgcn+lkp --tag dev_h4sg0 --sg 0 --kw '{"heads":4}'
python exp.py --data florence --dev --models psgcn+lkp --tag dev_h4res --sg 0 --kw '{"heads":4,"res":true}'
python exp.py --data florence --dev --models pgcn+lkp --tag dev_h4det --sg 0.1 --kw '{"heads":4,"sg_detach":true}'
python exp.py --data utk --dev --models pgcn+gap --tag dev_gap
python exp.py --data utk --dev --models psgcn+gap --tag dev_gap
python exp.py --data utk --dev --models pgcn+lkp --tag dev_h4sg0 --sg 0 --kw '{"heads":4}'
python exp.py --data utk --dev --models pgcn+lkp --tag dev_h4res --sg 0 --kw '{"heads":4,"res":true}'
python exp.py --data utk --dev --models psgcn+lkp --tag dev_h4sg0 --sg 0 --kw '{"heads":4}'
python exp.py --data utk --dev --models psgcn+lkp --tag dev_h4res --sg 0 --kw '{"heads":4,"res":true}'
python exp.py --data utk --dev --models pgcn+lkp --tag dev_h4det --sg 0.1 --kw '{"heads":4,"sg_detach":true}'
python exp.py --data msr --models pgcn+lkp --tag v2 --sg 0 --kw '{"heads":4}'
python exp.py --data msr --models psgcn+lkp --tag v2 --sg 0 --kw '{"heads":4}'
python exp.py --data msr --models pgcn+gap --tag repro
python exp.py --data msr --models psgcn+gap --tag repro
python exp.py --data msr --models pgcn+gapmlp --tag repro
python exp.py --data msr --models psgcn+gapmlp --tag repro
python exp.py --data msr --models pgcn+attn --tag repro
python exp.py --data msr --models pgcn+tf --tag repro
python exp.py --data msr --models stgcn --tag repro
python exp.py --data msr --models ctrgcn --tag repro
python exp.py --data msr --models lstm --tag repro
python exp.py --data msr --models sttr --tag repro
python exp.py --data florence --models pgcn+lkp --tag v2 --sg 0 --kw '{"heads":4}'
python exp.py --data florence --models psgcn+lkp --tag v2 --sg 0 --kw '{"heads":4}'
python exp.py --data florence --models pgcn+gap --tag repro
python exp.py --data florence --models psgcn+gap --tag repro
python exp.py --data florence --models pgcn+gapmlp --tag repro
python exp.py --data florence --models psgcn+gapmlp --tag repro
python exp.py --data florence --models pgcn+attn --tag repro
python exp.py --data florence --models pgcn+tf --tag repro
python exp.py --data florence --models stgcn --tag repro
python exp.py --data florence --models ctrgcn --tag repro
python exp.py --data florence --models lstm --tag repro
python exp.py --data florence --models sttr --tag repro
python exp.py --data utk --models pgcn+lkp --tag v2 --sg 0 --kw '{"heads":4}'
python exp.py --data utk --models psgcn+lkp --tag v2 --sg 0 --kw '{"heads":4}'
python exp.py --data utk --models pgcn+gap --tag repro
python exp.py --data utk --models psgcn+gap --tag repro
python exp.py --data utk --models pgcn+gapmlp --tag repro
python exp.py --data utk --models psgcn+gapmlp --tag repro
python exp.py --data utk --models pgcn+attn --tag repro
python exp.py --data utk --models pgcn+tf --tag repro
python exp.py --data utk --models stgcn --tag repro
python exp.py --data utk --models ctrgcn --tag repro
python exp.py --data utk --models lstm --tag repro
python exp.py --data utk --models sttr --tag repro
python exp.py --data msr --dev --models pgcn+lkp --sg 0 --tag dab_lag4 --kw '{"heads":4,"n_lags":4}'
python exp.py --data msr --dev --models pgcn+lkp --sg 0 --tag dab_lag1 --kw '{"heads":4,"n_lags":1}'
python exp.py --data msr --dev --models pgcn+lkp --sg 0 --tag dab_lagcat --kw '{"heads":4,"agg":"concat"}'
python exp.py --data msr --dev --models pgcn+lkp --sg 0 --tag dab_lam01 --kw '{"heads":4,"lam":0.1}'
python exp.py --data msr --dev --models pgcn+lkp --sg 0 --tag dab_lam001 --kw '{"heads":4,"lam":0.01}'
python exp.py --data msr --dev --models pgcn+lkp --sg 0 --tag dab_d8 --kw '{"heads":4,"d":8}'
python exp.py --data msr --dev --models pgcn+lkp --sg 0 --tag dab_h1 --kw '{"heads":1}'
python exp.py --data florence --dev --models pgcn+lkp --sg 0 --tag dab_lag4 --kw '{"heads":4,"n_lags":4}'
python exp.py --data florence --dev --models pgcn+lkp --sg 0 --tag dab_lag1 --kw '{"heads":4,"n_lags":1}'
python exp.py --data florence --dev --models pgcn+lkp --sg 0 --tag dab_lagcat --kw '{"heads":4,"agg":"concat"}'
python exp.py --data florence --dev --models pgcn+lkp --sg 0 --tag dab_lam01 --kw '{"heads":4,"lam":0.1}'
python exp.py --data florence --dev --models pgcn+lkp --sg 0 --tag dab_lam001 --kw '{"heads":4,"lam":0.01}'
python exp.py --data florence --dev --models pgcn+lkp --sg 0 --tag dab_d8 --kw '{"heads":4,"d":8}'
python exp.py --data florence --dev --models pgcn+lkp --sg 0 --tag dab_h1 --kw '{"heads":1}'
python exp.py --data utk --dev --models pgcn+lkp --sg 0 --tag dab_lag4 --kw '{"heads":4,"n_lags":4}'
python exp.py --data utk --dev --models pgcn+lkp --sg 0 --tag dab_lag1 --kw '{"heads":4,"n_lags":1}'
python exp.py --data utk --dev --models pgcn+lkp --sg 0 --tag dab_lagcat --kw '{"heads":4,"agg":"concat"}'
python exp.py --data utk --dev --models pgcn+lkp --sg 0 --tag dab_lam01 --kw '{"heads":4,"lam":0.1}'
python exp.py --data utk --dev --models pgcn+lkp --sg 0 --tag dab_lam001 --kw '{"heads":4,"lam":0.01}'
python exp.py --data utk --dev --models pgcn+lkp --sg 0 --tag dab_d8 --kw '{"heads":4,"d":8}'
python exp.py --data utk --dev --models pgcn+lkp --sg 0 --tag dab_h1 --kw '{"heads":1}'
python exp.py --data msr --models pgcn+lkp --tag v2sg --sg 0.1 --kw '{"heads":4,"sg_detach":true}'
python robust.py --data florence --tag repro --models pgcn+gap psgcn+gap pgcn+tf pgcn+attn pgcn+gapmlp stgcn ctrgcn lstm sttr
python robust.py --data florence --tag v2 --kw '{"heads":4}' --models pgcn+lkp psgcn+lkp
python robust.py --data utk --tag repro --models pgcn+gap psgcn+gap pgcn+tf pgcn+attn pgcn+gapmlp stgcn ctrgcn lstm sttr
python robust.py --data utk --tag v2 --kw '{"heads":4}' --models pgcn+lkp psgcn+lkp
python robust.py --data msr --tag repro --models pgcn+gap psgcn+gap pgcn+tf pgcn+attn pgcn+gapmlp stgcn ctrgcn lstm sttr
python robust.py --data msr --tag v2 --kw '{"heads":4}' --models pgcn+lkp psgcn+lkp
python analysis.py --data msr --tags v2 v2sg --kw '{"heads":4}'
python summarize.py
