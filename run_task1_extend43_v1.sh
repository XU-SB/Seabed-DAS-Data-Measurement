#!/bin/bash
# Muroto DAS -- Study 1: TEST extension of the DEEP section from 34.80 to 43.10 km.
# The final model (vs_model_v15_passive_ms1_10.48-34.80km_20261117_1543) is NOT changed.
# Every new file carries "ext43" in its name; model/section names also carry the km range.
#
# Same processing as the final model (record v9 section 2):
#   picks      pick_fundamental_v3_5 via run_task1_windows_v1.py, same caches/guide/corridor
#              as the DEEP reference picker CSV (18.20-26.50 km)
#   5 km       span 30.20-43.10, step 1 km -> 30.20-35.20 ... 37.20-42.20 + 38.10-43.10 (9)
#   10 km      span 26.20-43.10, step 2 km -> 26.20-36.20 ... 32.20-42.20 + 33.10-43.10 (5)
#   inversion  invert_vs_v5.py, pl, clear-min 2.0, kbins-min 8, z0 1-400 m, beta 1.03-1.07 +
#              1.17; band 0.55-2.0 Hz (5 km) and 0.3-2.0 Hz (10 km)
#   sections   section_vs_v2.py (5 km: 17 final + 9 new), section_vs_v3.py (long: 6 final + 5 new)
#   model      make_vs_model_v15.py, full and --clean
#   check      extend43_tools_v1.py table / compare
# The 1.6 deg turn at 36.86 km is inside the new windows (1/cos 1.6 deg = 1.0004, negligible).
#
# Outputs (out/ and fig/):
#   fundamental_DEEP_d2d3_ext43_v35_L5_<range>km_*.csv / L10        picks (+ png)
#   vs_profile_v5_DEEP_d2d3_ext43_v35_L5_<range>km_fin1_*.csv       5 km inversions
#   vs_profile_v5_DEEP_d2d3_ext43_v35_L10_<range>km_long1_*.csv     10 km inversions
#   vs_section_passive_final1_ext43_10.48-43.10km_*.csv/png         5 km section
#   vs_section_passive_long1_ext43_10.48-43.10km_*.csv/png          long section
#   vs_model_v15[_clean]_passive_ms1_ext43_10.48-43.10km_*.csv/png  extended model
#   ext43_table_v1_*.csv, ext43_compare_v1_*.csv, ext43_compare_v1_10.48-43.10km_*.png
#
# Usage (from study1_passive/code; extend43_tools_v1.py in the same directory):
#   setsid nohup bash run_task1_extend43_v1.sh > ../out/extend43_v1_$(date +%Y%m%d_%H%M).log 2>&1 < /dev/null &
# Progress:  grep -a "^=== " ../out/extend43_v1_*.log | tail -3
# Finished when the log ends with "=== end".
set -u
cd "$(dirname "$0")"
OUT=../out
echo "=== start $(date)"

REFD=$(ls -t $OUT/fundamental_DEEP_d2d3_v35_18.20-26.50km_*.csv 2>/dev/null | head -1)
[ -z "$REFD" ] && { echo "STOP: DEEP reference picker CSV (18.20-26.50 km) missing"; exit 1; }
echo "reference: $(basename $REFD)"

# --- 0. the DEEP caches must reach 43.10 km
echo "=== 0. cache coverage $(date)"
python3 extend43_tools_v1.py caches --like "$REFD" --km0 26.20 --km1 43.10 || exit 1

# --- final profiles of the published model (from the vp_sensitivity_v2 log, 2026-12-08)
FIN5="
vs_profile_v5_TARGET_d2d3_v35_w5_10.48-15.47km_fin1_10.48-15.47km_20261117_1059.csv
vs_profile_v5_TARGET_d2d3_v35_w5_11.48-16.48km_fin1_11.48-16.48km_20261117_1059.csv
vs_profile_v5_TARGET_d2d3_v35_w5_12.48-17.48km_fin1_12.48-17.48km_20261117_1100.csv
vs_profile_v5_TARGET_d2d3_v35_w5_13.01-18.00km_fin1_13.01-18.00km_20261117_1100.csv
vs_profile_v5_DEEP_d2d3_v35_L5_18.20-23.20km_fin1_18.20-23.20km_20261117_1100.csv
vs_profile_v5_DEEP_d2d3_v35_L5_19.20-24.20km_fin1_19.20-24.20km_20261117_1101.csv
vs_profile_v5_DEEP_d2d3_v35_L5_20.20-25.20km_fin1_20.20-25.20km_20261117_1101.csv
vs_profile_v5_DEEP_d2d3_v35_L5_21.20-26.20km_fin1_21.20-26.20km_20261117_1101.csv
vs_profile_v5_DEEP_d2d3_v35_L5_22.20-27.20km_fin1_22.20-27.20km_20261117_1102.csv
vs_profile_v5_DEEP_d2d3_v35_L5_23.20-28.20km_fin1_23.20-28.20km_20261117_1102.csv
vs_profile_v5_DEEP_d2d3_v35_L5_24.20-29.20km_fin1_24.20-29.20km_20261117_1103.csv
vs_profile_v5_DEEP_d2d3_v35_L5_25.20-30.20km_fin1_25.20-30.20km_20261117_1103.csv
vs_profile_v5_DEEP_d2d3_v35_L5_26.20-31.20km_fin1_26.20-31.20km_20261117_1103.csv
vs_profile_v5_DEEP_d2d3_v35_L5_27.20-32.20km_fin1_27.20-32.20km_20261117_1104.csv
vs_profile_v5_DEEP_d2d3_v35_L5_28.20-33.20km_fin1_28.20-33.20km_20261117_1104.csv
vs_profile_v5_DEEP_d2d3_v35_L5_29.20-34.20km_fin1_29.20-34.20km_20261117_1105.csv
vs_profile_v5_DEEP_d2d3_v35_L5_29.80-34.80km_fin1_29.80-34.80km_20261117_1105.csv"
FINL="
vs_profile_v5_TARGET_d2d3_v35_L7.52_10.48-18.00km_long1_10.48-18.00km_20261117_1426.csv
vs_profile_v5_DEEP_d2d3_v35_L10_18.20-28.20km_long1_18.20-28.20km_20261117_1421.csv
vs_profile_v5_DEEP_d2d3_v35_L10_20.20-30.20km_long1_20.20-30.20km_20261117_1422.csv
vs_profile_v5_DEEP_d2d3_v35_L10_22.20-32.20km_long1_22.20-32.20km_20261117_1423.csv
vs_profile_v5_DEEP_d2d3_v35_L10_24.20-34.20km_long1_24.20-34.20km_20261117_1424.csv
vs_profile_v5_DEEP_d2d3_v35_L10_24.80-34.80km_long1_24.80-34.80km_20261117_1424.csv"
P5=""; PL=""
for f in $FIN5; do [ -f "$OUT/$f" ] || { echo "STOP: missing $f"; exit 1; }; P5="$P5 $OUT/$f"; done
for f in $FINL; do [ -f "$OUT/$f" ] || { echo "STOP: missing $f"; exit 1; }; PL="$PL $OUT/$f"; done

# --- 1-2. new picks and inversions
for L in 5 10; do
    if [ $L = 5 ]; then SPAN="30.20 43.10"; STEP=1; FB="0.55 2.0"; SUF=fin1
    else                SPAN="26.20 43.10"; STEP=2; FB="0.3 2.0";  SUF=long1; fi
    echo; echo "=== 1. picks, ${L} km sub-arrays, span $SPAN km $(date)"
    WLOG=$(mktemp)
    python3 run_task1_windows_v1.py --like "$REFD" --span $SPAN --length $L --step $STEP \
            --tag DEEP_d2d3_ext43 2>&1 | tee "$WLOG" | grep -E "windows of|ok ->|FAILED|STOP|fibre"
    for r in $(grep -o "ok -> [0-9.]*-[0-9.]*" "$WLOG" | awk '{print $3}'); do
        PICK=$(ls -t $OUT/fundamental_DEEP_d2d3_ext43_v35_L${L}_${r}km_*.csv 2>/dev/null | head -1)
        [ -z "$PICK" ] && { echo "  no pick for $r"; continue; }
        TAG=$(basename "$PICK" | sed -E 's/^fundamental_//; s/_[0-9]{8}_[0-9]{4}.*$//')_${SUF}
        echo; echo "=== 2. inversion $r km (${L} km): $(basename $PICK) $(date)"
        python3 invert_vs_v5.py --csv "$PICK" --tag "$TAG" --fband $FB --param pl \
                --clear-min 2.0 --kbins-min 8 --z0 1 400 2>&1 | tr '\r' '\n' | \
            grep -E "^fibre|^ridge/|^\[pl|^residual|^90 %|^Vs \(|^ +[0-9]+ m |wrote|only .* usable|Error"
        F=$(ls -t $OUT/vs_profile_v5_${TAG}_*.csv 2>/dev/null | head -1)
        if [ -n "$F" ]; then
            [ $L = 5 ] && P5="$P5 $F" || PL="$PL $F"
        else
            echo "  -> inversion FAILED for $r (left out)"
        fi
    done
    rm -f "$WLOG"
done

# --- 3. sections and model
echo; echo "=== 3. 5 km section (17 final + new) $(date)"
python3 section_vs_v2.py --csv $P5 --tag passive_final1_ext43
SEC=$(ls -t $OUT/vs_section_passive_final1_ext43_*.csv 2>/dev/null | head -1)
echo "=== 3. long section (6 final + new) $(date)"
python3 section_vs_v3.py --csv $PL --tag passive_long1_ext43
LONG=$(ls -t $OUT/vs_section_passive_long1_ext43_*.csv 2>/dev/null | head -1)
[ -z "$SEC" ] || [ -z "$LONG" ] && { echo "STOP: section CSV missing"; exit 1; }
echo "=== 3. extended multi-aperture model $(date)"
python3 make_vs_model_v15.py --csv "$SEC" --csv-long "$LONG" --tag passive_ms1_ext43
python3 make_vs_model_v15.py --csv "$SEC" --csv-long "$LONG" --tag passive_ms1_ext43 --clean

# --- 4. summaries
echo; echo "=== 4. table of the new sub-arrays $(date)"
python3 extend43_tools_v1.py table
echo; echo "=== 4. extended vs final model $(date)"
python3 extend43_tools_v1.py compare
echo "=== end $(date)"
