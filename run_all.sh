#!/bin/bash
exec "$(cd "$(dirname "$0")" && pwd)/src/run_all.sh" "$@"
