#!/system/bin/sh
# adb shell -T sh -c ... ; stdout is watchdog-only, stderr is runtime-only.
# Keep the guard on the phone even if the host cannot read another message.
pid=
# The crossover runner hashes raw model output. Buffer guard messages
# separately until the child exits so progress lines cannot interleave.
if [ "${ML2_CAPTURE_OUTPUT:-0}" = 1 ]; then
    samples=$(mktemp "${TMPDIR:-/data/local/tmp}/ml2-samples.XXXXXXXX") || exit 42
    trap 'cat "$samples" >&2; rm -f "$samples"' EXIT
    exec 4>&1 >"$samples"
else
    exec 4>/dev/null
fi
abort() {
    trap - HUP INT TERM PIPE
    if [ -n "$pid" ]; then
        kill -KILL "$pid" 2>/dev/null
        wait "$pid" 2>/dev/null
    fi
    echo "abort $1"
    exit 42
}
clock() {
    read -r tick rest < /proc/uptime || abort clock
    case "$tick" in *[!0-9.]*|'') abort clock;; esac
    seconds=${tick%%.*}
    [ "$seconds" -ge 0 ] || abort clock
}
sample() {
    battery=$(timeout 2 dumpsys battery) || abort battery_unavailable
    case "$battery" in *"UPDATES STOPPED"*) abort battery_frozen;; esac
    values=$(printf '%s\n' "$battery" | awk '
        $1=="temperature:" { t=$2; nt++ }
        $1=="status:" { s=$2; ns++ }
        $1=="level:" { l=$2; nl++ }
        $1=="voltage:" { v=$2 }
        $1=="Charge" && $2=="counter:" { c=$3 }
        END {
            if (nt!=1 || ns!=1 || nl!=1 || t!~/^[0-9]+$/ || s!~/^[2-5]$/ ||
                l!~/^[0-9]+$/ || l>100 || t<=0) exit 1
            print t, s, l, (v~/^[0-9]+$/ ? v : "-"), (c~/^[0-9]+$/ ? c : "-")
        }') || abort battery_missing
    set -- $values
    [ "$1" -lt 420 ] || abort "battery_limit_$1"
    thermal=$(timeout 2 dumpsys thermalservice) || abort thermal_unavailable
    status=$(printf '%s\n' "$thermal" | awk '
        $1=="Thermal" && $2=="Status:" { t=$3; n++ }
        END { if (n!=1 || t!~/^[0-6]$/) exit 1; print t }') || abort thermal_missing
    [ "$status" -lt 3 ] || abort "thermal_severe_$status"
    rss=-
    if [ -n "$pid" ]; then
        rss=$(awk '/^VmRSS:/ {print $2}' "/proc/$pid/status" 2>/dev/null)
        if [ -z "$rss" ]; then
            # During exit the address space can vanish before kill -0
            # stops finding the child. Recheck once, including its state.
            sleep 0.1
            rss=$(awk '/^VmRSS:/ {print $2} /^State:/ && $2~/^[ZX]$/ {print "-"}' "/proc/$pid/status" 2>/dev/null)
            if [ -z "$rss" ]; then
                kill -0 "$pid" 2>/dev/null && abort rss_missing
                rss=-
            fi
        fi
    fi
    freq=
    for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq; do
        [ -r "$f" ] || continue
        read -r khz < "$f" || continue
        cpu=${f%/cpufreq/*}
        freq="$freq ${cpu##*cpu}:$khz"
    done
    clock
    [ "$seconds" -lt "$end" ] || abort deadline
    [ "$((seconds-last))" -le 5 ] || abort stale_telemetry
    last=$seconds
    echo "sample $tick $values $status $rss$freq" || abort disconnected
}
clock
last=$seconds
end=$((seconds+$1))
shift
sample
exec 3<&0
"$@" <&3 3<&- >&4 4>&- &
pid=$!
trap 'abort disconnected' HUP INT TERM PIPE
exec 3<&- 4>&-
while kill -0 "$pid" 2>/dev/null; do
    sleep 1
    sample
done
wait "$pid"
rc=$?
pid=
trap - HUP INT TERM PIPE
sample
exit "$rc"
