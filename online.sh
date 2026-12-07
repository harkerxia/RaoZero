#!/usr/bin/env bash
# ./online.sh [--bc] [room|--1v1] [games]; full options: --help
set -e
cd "$(dirname "$0")"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
exec "${RAOZERO_PYTHON:-$HOME/venvs/raozero/bin/python}" -m raobot.remote.online "$@"
