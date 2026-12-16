#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
scratch=$(mktemp -d)
trap 'rm -f "$scratch/projection.o" "$scratch/oracle"; rmdir "$scratch"' EXIT
clang -x cl -cl-std=CL1.2 -Werror -fsyntax-only ../projection.cl
clang -O2 -x cl -cl-std=CL1.2 -Werror -DML2_GROUPED=1 -DML2_RESIDENT_FFN=1 -cl-fp32-correctly-rounded-divide-sqrt -c ../projection.cl -o "$scratch/projection.o"
clang++ -std=c++20 -O2 -pthread oracle.cpp "$scratch/projection.o" -o "$scratch/oracle"
"$scratch/oracle"
