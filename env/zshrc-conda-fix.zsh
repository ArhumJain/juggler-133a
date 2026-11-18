if (( $+functions[__conda_exe] )); then
    __conda_exe() (
        unset PYTHONPATH DYLD_LIBRARY_PATH
        "$CONDA_EXE" $_CE_M $_CE_CONDA "$@"
    )
fi
