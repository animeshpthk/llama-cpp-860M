#!/bin/sh
# TuneD [script] plugin hook: cap CPU boost at 3.5 GHz while the profile is active.
# TuneD calls this with "start" on profile load and "stop" on unload; the stop
# branch must restore the hardware maximum or the cap outlives the profile.
CAP=3500000
case "$1" in
    start)
        for p in /sys/devices/system/cpu/cpufreq/policy*; do
            echo "$CAP" > "$p/scaling_max_freq" 2>/dev/null || true
        done
        ;;
    stop)
        for p in /sys/devices/system/cpu/cpufreq/policy*; do
            max=$(cat "$p/cpuinfo_max_freq" 2>/dev/null) || continue
            echo "$max" > "$p/scaling_max_freq" 2>/dev/null || true
        done
        ;;
esac
exit 0
