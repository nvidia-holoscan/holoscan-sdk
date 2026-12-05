#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

usage() {
    printf 'Usage: %s {measure|check} RESULTS COMMAND [ARG ...]\n' "$0" >&2
    exit 2
}

if [ "$#" -lt 3 ]; then
    usage
fi

mode=$1
results=$2
shift 2

case "$mode" in
    measure)
        # Clear stale results, run the benchmark, and record exit 77 for the checker.
        rm -f "$results" "$results.skipped" || exit 1
        "$@"
        status=$?
        if [ "$status" -eq 77 ]; then
            touch "$results.skipped" || exit 1
        fi
        exit "$status"
        ;;
    check)
        # Propagate a recorded skip or run the baseline checker.
        if [ -f "$results.skipped" ]; then
            echo "SKIP: the inference dispatch benchmark was skipped."
            exit 77
        fi
        exec "$@"
        ;;
    *)
        usage
        ;;
esac
