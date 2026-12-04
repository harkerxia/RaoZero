#!/usr/bin/env bash
# Put the official BC bot in a private lobby on generals.io. Usage: ./online.sh [room] [games]
# room defaults to raozero (https://generals.io/games/<room>); without games it rejoins after every game until
# Ctrl+C. A lone number is the game count: ./online.sh 5 plays 5 games in raozero.
set -e
cd "$(dirname "$0")"
room=raozero
games=0
if [ $# -ge 2 ]; then
  room="$1"; games="$2"
elif [ $# -eq 1 ]; then
  if [[ "$1" =~ ^[0-9]+$ ]]; then games="$1"; else room="$1"; fi
fi
exec "$HOME/venvs/raozero/bin/python" -m raobot.online --lobby "$room" --games "$games"
