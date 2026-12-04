#!/usr/bin/env bash
# Play against the official BC bot. Usage: ./play.sh [seed]
# Without a seed a random one is picked; it is printed so the same maps can be replayed with ./play.sh <seed>.
set -e
cd "$(dirname "$0")"
seed="${1:-$RANDOM}"
echo "Seed: $seed"
exec "$HOME/venvs/raozero/bin/python" -m raobot.play checkpoints/bc_long3/bc.eqx --seed "$seed"
