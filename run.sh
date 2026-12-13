#!/bin/sh
# Start the web UI and open it in the browser. Extra arguments are passed on, e.g.  ./run.sh --port 9000
cd "$(dirname "$0")" || exit 1
exec python -m harness serve --open "$@"
