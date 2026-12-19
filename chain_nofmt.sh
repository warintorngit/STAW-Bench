#!/bin/bash
# wait for main run, then re-run Typhoon and Gemma 3 without schema-constrained decoding
until grep -q "ALL DONE$" /content/shift.log; do sleep 60; done
cp /content/run_shift.py /content/code/run_shift.py
mkdir -p /content/shift_out/failed && mv /content/shift_out/*typhoon2.1-gemma3-12b.json* /content/shift_out/done_scb10x_typhoon2.1-gemma3-12b /content/shift_out/failed/ 2>/dev/null
cd /content/code && SHIFT_NOFORMAT=1 SHIFT_MODELS="scb10x/typhoon2.1-gemma3-12b,gemma3:12b" python run_shift.py > /content/shift_nofmt.log 2>&1
