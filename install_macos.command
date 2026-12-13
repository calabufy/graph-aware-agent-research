#!/bin/bash
cd "$(dirname "$0")" || exit 1
if ! command -v python3.11 >/dev/null 2>&1; then
  echo "Требуется Python 3.11: https://www.python.org/downloads/"
  exit 1
fi
python3.11 install_benchmarks.py "$@"
