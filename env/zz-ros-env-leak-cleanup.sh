# Local fix (not from RoboStack; safe to keep across env updates).
#
# RoboStack's ROS setup.sh exports PYTHONPATH, DYLD_LIBRARY_PATH, a PATH entry
# and ROS_AUTOMATIC_DISCOVERY_RANGE on activation, but the generated
# ros-jazzy-ros-workspace_deactivate.sh never removes them. Left behind, base
# conda's Python (3.12, OpenSSL 3.0) loads this env's py3.11 packages and
# libc++/libcrypto, giving "Error while loading conda entry point ... Symbol
# not found" on every later conda command.
#
# Conda has already rewritten PATH and still has CONDA_PREFIX set when this
# runs, so strip any entry under this env's prefix; other entries are kept.

__ros_leak_strip() {
    # Print colon-list $1 without empty entries or entries under prefix $2.
    __rls_rest="$1:"
    __rls_out=""
    while [ -n "$__rls_rest" ]; do
        __rls_entry="${__rls_rest%%:*}"
        __rls_rest="${__rls_rest#*:}"
        case "$__rls_entry" in
            "" | "$2" | "$2"/*) ;;
            *) __rls_out="${__rls_out:+$__rls_out:}$__rls_entry" ;;
        esac
    done
    printf '%s' "$__rls_out"
    unset __rls_rest __rls_out __rls_entry
}

if [ -n "${CONDA_PREFIX:-}" ]; then
    PATH="$(__ros_leak_strip "$PATH" "$CONDA_PREFIX")"
    export PATH

    __rls_val="$(__ros_leak_strip "${PYTHONPATH:-}" "$CONDA_PREFIX")"
    if [ -n "$__rls_val" ]; then export PYTHONPATH="$__rls_val"; else unset PYTHONPATH; fi

    __rls_val="$(__ros_leak_strip "${DYLD_LIBRARY_PATH:-}" "$CONDA_PREFIX")"
    if [ -n "$__rls_val" ]; then export DYLD_LIBRARY_PATH="$__rls_val"; else unset DYLD_LIBRARY_PATH; fi

    unset __rls_val ROS_AUTOMATIC_DISCOVERY_RANGE
fi
unset -f __ros_leak_strip
