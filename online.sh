#!/usr/bin/env bash
# Put the bot on generals.io. Usage: ./online.sh [--bc] [room|--1v1] [games]
# Plays with the PPO weights (checkpoints/ppo1/best.eqx); --bc, anywhere in the arguments, uses the BC weights
# (checkpoints/bc_long3/bc.eqx) instead. room defaults to raozero (https://generals.io/games/<room>); --1v1 joins
# the 1v1 ladder queue instead. Without games it rejoins after every game until Ctrl+C. A lone number is the game
# count: ./online.sh 5 plays 5 games in raozero, ./online.sh --1v1 5 plays 5 ladder games.
set -e
cd "$(dirname "$0")"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"  # use ~0.3 GB, not most of the GPU
model=checkpoints/ppo1/best.eqx
args=()
for x in "$@"; do
  if [ "$x" = "--bc" ]; then model=checkpoints/bc_long3/bc.eqx; else args+=("$x"); fi
done
set -- "${args[@]}"
where=(--lobby raozero)
games=0
if [ $# -ge 2 ]; then
  where=(--lobby "$1"); games="$2"
elif [ $# -eq 1 ]; then
  if [[ "$1" =~ ^[0-9]+$ ]]; then games="$1"; else where=(--lobby "$1"); fi
fi
[ "${where[1]}" = "--1v1" ] && where=(--1v1)
exec "$HOME/venvs/raozero/bin/python" -m raobot.online "${where[@]}" --games "$games" --model "$model"
