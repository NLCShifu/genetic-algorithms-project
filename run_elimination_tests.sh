#!/usr/bin/env bash
# Opens 3 terminals, each running the elimination benchmark on one instance:
#   tour50  x 10 runs, tour250 x 3 runs, tour500 x 1 run
# The output of each terminal is also saved to test_results/elimination_<tour>_<date>.log
#
# Usage:  ./run_elimination_tests.sh

cd "$(dirname "$0")" || exit 1
mkdir -p test_results
stamp=$(date +%Y%m%d_%H%M%S)

launch() {
    local tour=$1 runs=$2
    local log="test_results/elimination_${tour%.csv}_${stamp}.log"
    gnome-terminal --title="elimination ${tour} x${runs}" -- bash -c \
        ".venv/bin/python test_elimination.py ${tour} ${runs} 2>&1 | tee '${log}'; \
         echo; echo 'Finished. Output saved to ${log}. Press Enter to close.'; read"
}

launch tour50.csv 10
launch tour250.csv 3
launch tour500.csv 1
