"""Local human play. Shared policy code lives in raobot.policy."""
import argparse
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from raobot.settings import ROOT, CONFIG, BC_MODEL, OPENING
from raobot.policy import blocked, choose, select
from raobot.rules import for_name


def make_env(cfg, rules="current"):
    from evals import eval_human
    env = eval_human._make_env(cfg)
    for name, value in for_name(rules).items():
        setattr(env, name, value)
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default=str(BC_MODEL))
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--grid-size", type=int)
    parser.add_argument("--truncation", type=int)
    parser.add_argument("--player", type=int, choices=(0, 1), default=0)
    parser.add_argument("--replay")
    parser.add_argument("--rules", choices=("current", "replay"), default="current")
    args = parser.parse_args()

    from evals import eval_human
    from evals.agent import Agent

    agent = Agent.load(args.model, args.config)
    agent.greedy_fn = choose
    cfg = agent.config
    cfg.eval_grid_size = args.grid_size or cfg.max_grid_size
    if args.truncation:
        cfg.truncation = args.truncation
    replay_grid = eval_human.extract_grid_from_log(args.replay, cfg.pad_to) if args.replay else None
    print(f"Loaded {args.model} ({agent.param_count():,} params), rules={args.rules}")
    print(eval_human.__doc__)
    eval_human.run(agent, cfg, game_speed=args.speed, seed=args.seed, replay_grid=replay_grid,
                   human_player=args.player, env=make_env(cfg, args.rules),
                   log_dir=str(ROOT / "checkpoints/logs/play"))


if __name__ == "__main__":
    main()
