"""
Run an OASIS multi-agent social media simulation and save results to SQLite.

Supports both Reddit and Twitter platforms with configurable user profiles.

Usage:
    # Set your API key first:
    #   $env:OPENAI_API_KEY="sk-..."
    #
    # Reddit simulation (default):
    #   python scripts/run_oasis_simulation.py --platform reddit --steps 30
    #
    # Twitter simulation:
    #   python scripts/run_oasis_simulation.py --platform twitter --steps 30
    #
    # With custom generated profiles:
    #   python scripts/run_oasis_simulation.py --platform reddit --profile-path data/reddit/generated_users_200.json --steps 30
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

REDDIT_ACTIONS_DEFAULT = [
    "CREATE_POST", "CREATE_COMMENT", "LIKE_POST",
    "DISLIKE_POST", "FOLLOW", "UNFOLLOW", "REPOST",
]

TWITTER_ACTIONS_DEFAULT = [
    "CREATE_POST", "LIKE_POST", "FOLLOW",
    "REPOST", "QUOTE_POST", "DO_NOTHING",
]


def resolve_profile_path(args) -> str:
    """Determine which profile file to use.

    Search order:
      1. Explicit --profile-path
      2. data/<platform>/user_data_*.json  (generator output)
      3. data/<platform>/generated_users_*.json  (legacy)
      4. data/reddit/user_data_36.json  (built-in sample)
    """
    if args.profile_path:
        return str(Path(args.profile_path).resolve())

    platform_dir = PROJECT_ROOT / "data" / args.platform

    # Generator output (generator/reddit/user_generate.py writes user_data_<N>.json)
    user_data_files = sorted(platform_dir.glob("user_data_*.json"), reverse=True)
    if user_data_files:
        return str(user_data_files[0])

    # Legacy output from old scripts/generate_users.py
    generated = sorted(platform_dir.glob("generated_users_*.json"), reverse=True)
    if generated:
        return str(generated[0])

    fallback = PROJECT_ROOT / "data" / "reddit" / "user_data_36.json"
    if fallback.exists():
        return str(fallback)

    print("ERROR: No user profile file found.")
    print("Generate profiles first:")
    print("  python generator/reddit/user_generate.py")
    print("  python generator/twitter/gen.py")
    sys.exit(1)


async def main(args):
    if not os.environ.get("OPENAI_API_KEY"):
        print("ERROR: Set OPENAI_API_KEY environment variable first.")
        print('  PowerShell: $env:OPENAI_API_KEY="sk-..."')
        sys.exit(1)

    import oasis
    from oasis import ActionType, LLMAction
    from oasis import generate_reddit_agent_graph, generate_twitter_agent_graph
    from camel.models import ModelFactory
    from camel.types import ModelPlatformType, ModelType

    profile_path = resolve_profile_path(args)
    db_name = args.db_name or f"oasis_{args.platform}.db"
    db_path = str(PROJECT_ROOT / "data" / db_name)

    action_names = REDDIT_ACTIONS_DEFAULT if args.platform == "reddit" else TWITTER_ACTIONS_DEFAULT
    available_actions = [getattr(ActionType, a) for a in action_names]

    platform_type = (
        oasis.DefaultPlatformType.REDDIT if args.platform == "reddit"
        else oasis.DefaultPlatformType.TWITTER
    )
    graph_generator = (
        generate_reddit_agent_graph if args.platform == "reddit"
        else generate_twitter_agent_graph
    )

    print(f"Platform:     {args.platform}")
    print(f"Profile path: {profile_path}")
    print(f"Database:     {db_path}")
    print(f"Steps:        {args.steps}")
    print(f"Actions:      {action_names}")

    model = ModelFactory.create(
        model_platform=ModelPlatformType.OPENAI,
        model_type=ModelType.GPT_4O_MINI,
    )

    print("\nGenerating agent graph...")
    agent_graph = await graph_generator(
        profile_path=profile_path,
        model=model,
        available_actions=available_actions,
    )

    print("Creating environment...")
    env = oasis.make(
        agent_graph=agent_graph,
        platform=platform_type,
        database_path=db_path,
    )

    await env.reset()
    print("Environment reset. Starting simulation...\n")

    for step in range(args.steps):
        print(f"  Step {step + 1}/{args.steps}...")
        actions = {
            agent: LLMAction()
            for _, agent in env.agent_graph.get_agents()
        }
        await env.step(actions)

    await env.close()
    print(f"\nSimulation complete! Data saved to: {db_path}")
    print("Next step — run the ingestion pipeline:")
    print(f"  python scripts/oasis_to_tgm.py --db-path {db_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run OASIS simulation")
    parser.add_argument(
        "--platform", type=str, default="reddit", choices=["reddit", "twitter"],
        help="Simulation platform (default: reddit)",
    )
    parser.add_argument(
        "--steps", type=int, default=30,
        help="Number of simulation rounds (default: 30)",
    )
    parser.add_argument(
        "--profile-path", type=str, default=None,
        help="Path to user profile JSON (default: auto-detect)",
    )
    parser.add_argument(
        "--db-name", type=str, default=None,
        help="Output database filename (default: oasis_<platform>.db)",
    )
    args = parser.parse_args()
    asyncio.run(main(args))
