#!/bin/sh
# TuneD [script] plugin hook: cap CPU boost at 3.5 GHz while the profile is active.
# TuneD calls this with "start" on profile load and "stop" on unload; the stop
# branch must restore the hardware maximum or the cap outlives the profile.
CAP=3500000
PROFILE=/sys/firmware/acpi/platform_profile
case "$1" in
    start)
        # PPD writes platform_profile for its own profile; write it again here so
        # the 65 W ceiling holds whichever daemon runs last
        echo performance > "$PROFILE" 2>/dev/null || true
        # cpuinfo_max_freq is the nominal clock until the [cpu] plugin enables
        # boost; wait for the range to widen, then clamp so the write is valid
        for p in /sys/devices/system/cpu/cpufreq/policy*; do
            i=0
            while [ "$i" -lt 20 ]; do
                top=$(cat "$p/cpuinfo_max_freq" 2>/dev/null) || break
                [ "$top" -ge "$CAP" ] && break
                sleep 0.1
                i=$((i + 1))
            done
            top=$(cat "$p/cpuinfo_max_freq" 2>/dev/null) || continue
            [ "$top" -lt "$CAP" ] && CAP_POLICY_VALUE=$top || CAP_POLICY_VALUE=$CAP
            echo "$CAP_POLICY_VALUE" > "$p/scaling_max_freq" 2>/dev/null || true
        done
        ;;
    stop)
        for p in /sys/devices/system/cpu/cpufreq/policy*; do
            max=$(cat "$p/cpuinfo_max_freq" 2>/dev/null) || continue
            echo "$max" > "$p/scaling_max_freq" 2>/dev/null || true
        done
        echo balanced > "$PROFILE" 2>/dev/null || true
        ;;
esac
exit 0
