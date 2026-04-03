"""
Run an OASIS multi-agent social media simulation and save results to SQLite.

Supports both Reddit and Twitter platforms with configurable user profiles.

Usage:
    # Set your API key first:
    #   $env:OPENAI_API_KEY="sk-..."
    #
    # Reddit (default actions match OASIS get_default_reddit_actions):
    #   .\\venv\\Scripts\\python.exe scripts/run_oasis_simulation.py --platform reddit --steps 30
    #
    # Twitter requires a CSV profile (user_char, username, description); see generator/twitter/gen.py
    #   .\\venv\\Scripts\\python.exe scripts/run_oasis_simulation.py --platform twitter --steps 30
    #
    # Gemini (set GEMINI_API_KEY; default model: gemini-2.5-flash):
    #   $env:GEMINI_API_KEY="..."
    #   .\\venv\\Scripts\\python.exe scripts/run_oasis_simulation.py --llm-provider gemini --steps 30
    #
    # Model pool across providers (random per-call selection in CAMEL ChatAgent):
    #   $env:OPENAI_API_KEY="sk-..."
    #   $env:GEMINI_API_KEY="..."
    #   $env:ANTHROPIC_API_KEY="..."
    #   .\\venv\\Scripts\\python.exe scripts/run_oasis_simulation.py --model-pool openai:gpt-4o-mini,gemini:gemini-2.5-flash,anthropic:claude-3-5-haiku-latest --steps 30
    #
    # Rate limits: use partial activation + step delay (omit agents = no LLM call that step)
    #   .\\venv\\Scripts\\python.exe scripts/run_oasis_simulation.py --platform reddit --max-users 50 --steps 50 --active-fraction 0.35 --llm-concurrency 2 --step-delay 1.5 --seed-posts 8
    # Do not pass a tiny --max-output-tokens (e.g. 120): CAMEL uses it as context budget.
    #
    # Fresh database:
    #   .\\venv\\Scripts\\python.exe scripts/run_oasis_simulation.py --fresh-db --platform reddit --steps 20
    #
    # Reddit: REFRESH is excluded from the tool list by default (LLMs often pick it
    # and produce few likes/comments). Full OASIS list: --full-cookbook-actions
"""

import argparse
import asyncio
import csv
import json
import os
import random
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

# Short, topic-diverse seed posts so feed/recsys is non-empty before LLM steps.
SEED_POST_CONTENTS = [
    "Hot take: the best way to learn a topic is to argue with someone who disagrees. Change my mind.",
    "Anyone else following the markets this week? What's your take on volatility?",
    "Recommendations for a good sci-fi series? I just finished one and need a new binge.",
    "Unpopular opinion: remote work is great for focus but bad for spontaneous collaboration.",
    "What's your go-to comfort food when you're stressed?",
    "Fitness check-in: what did you train today?",
    "Random question: if you could only keep one hobby, what would it be?",
    "Tech folks: are you bullish on open-source LLMs for the next 2 years? Why or why not?",
    "Travel thread: best city you've visited recently and one tip for first-timers.",
    "Politics aside, what policy change would improve your daily life the most?",
]


def resolve_profile_path(args) -> str:
    """Determine which profile file to use.

    Reddit: JSON list (user_data_*.json).
    Twitter: CSV with user_char, username, description (user_data_*.csv from generator).
    """
    if args.profile_path:
        return str(Path(args.profile_path).resolve())

    platform_dir = PROJECT_ROOT / "data" / args.platform

    if args.platform == "twitter":
        csv_files = sorted(platform_dir.glob("user_data_*.csv"), reverse=True)
        if csv_files:
            return str(csv_files[0])
        json_files = sorted(platform_dir.glob("user_data_*.json"), reverse=True)
        if json_files:
            print(
                "WARNING: Found JSON Twitter profiles, but OASIS expects CSV "
                "(user_char, username, description). Using JSON may fail. "
                "Regenerate with: python generator/twitter/gen.py"
            )
            return str(json_files[0])
    else:
        user_data_files = sorted(platform_dir.glob("user_data_*.json"), reverse=True)
        if user_data_files:
            return str(user_data_files[0])

    generated = sorted(platform_dir.glob("generated_users_*.json"), reverse=True)
    if generated:
        return str(generated[0])

    fallback = PROJECT_ROOT / "data" / "reddit" / "user_data_36.json"
    if fallback.exists():
        return str(fallback)

    print("ERROR: No user profile file found.")
    print("Generate profiles first:")
    print("  .venv\\Scripts\\python.exe generator/reddit/user_generate.py")
    print("  .venv\\Scripts\\python.exe generator/twitter/gen.py")
    sys.exit(1)


def maybe_limit_profiles(profile_path: str, max_users: int | None) -> tuple[str, int | None, int | None, str | None]:
    """Optionally limit profile file to the first N users (JSON list or CSV row set)."""
    if max_users is None:
        return profile_path, None, None, None
    if max_users <= 0:
        print("ERROR: --max-users must be a positive integer.")
        sys.exit(1)

    lower = profile_path.lower()
    if lower.endswith(".csv"):
        with open(profile_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames
            if not fieldnames:
                print("ERROR: CSV profile has no header row.")
                sys.exit(1)
            rows = list(reader)
        if not rows:
            print("ERROR: CSV profile is empty.")
            sys.exit(1)
        total_count = len(rows)
        selected_count = min(max_users, total_count)
        if selected_count == total_count:
            return profile_path, selected_count, total_count, None
        subset = rows[:selected_count]
        tmp = tempfile.NamedTemporaryFile(
            mode="w",
            suffix=f"_subset_{selected_count}.csv",
            prefix="oasis_profiles_",
            delete=False,
            encoding="utf-8",
            newline="",
        )
        with tmp:
            writer = csv.DictWriter(tmp, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(subset)
        return tmp.name, selected_count, total_count, tmp.name

    with open(profile_path, "r", encoding="utf-8") as f:
        profiles = json.load(f)

    if not isinstance(profiles, list):
        print("ERROR: Profile JSON must contain a list of users.")
        sys.exit(1)

    total_count = len(profiles)
    selected_count = min(max_users, total_count)

    if selected_count == total_count:
        return profile_path, selected_count, total_count, None

    subset = profiles[:selected_count]
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=f"_subset_{selected_count}.json",
        prefix="oasis_profiles_",
        delete=False,
        encoding="utf-8",
    ) as tmp:
        json.dump(subset, tmp, ensure_ascii=False, indent=2)
        temp_path = tmp.name

    return temp_path, selected_count, total_count, temp_path


def _apply_action_exclusions(
    actions: list,
    exclude_names: list[str],
) -> list:
    """Drop ActionType members matching exclude_names (.name or .value, case-insensitive)."""
    if not exclude_names:
        return list(actions)
    drop = {n.upper() for n in exclude_names}
    kept = []
    for a in actions:
        aname = getattr(a, "name", "") or ""
        aval = getattr(a, "value", "") or ""
        if aname.upper() in drop or aval.upper() in drop:
            continue
        kept.append(a)
    if not kept:
        sys.exit(
            f"ERROR: --exclude-actions removed every action ({exclude_names}). "
            "Use a smaller list or --full-cookbook-actions."
        )
    return kept


def resolve_exclude_list(args) -> list[str]:
    """Which ActionType names to remove from OASIS defaults."""
    if getattr(args, "full_cookbook_actions", False):
        return []
    raw = getattr(args, "exclude_actions", None)
    if raw is not None:
        s = raw.strip()
        if s.lower() in ("", "none"):
            return []
        return [x.strip().upper() for x in s.split(",") if x.strip()]
    # Default: Reddit models often spam REFRESH (passive reload, few edges in DB).
    if args.platform == "reddit":
        return ["REFRESH"]
    return []


def resolve_available_actions(
    platform: str,
    ActionType,
    exclude_names: list[str],
) -> tuple[list, str]:
    """OASIS defaults, optionally minus passive / unwanted tools."""
    if platform == "reddit":
        if not hasattr(ActionType, "get_default_reddit_actions"):
            raise RuntimeError("get_default_reddit_actions missing")
        base = list(ActionType.get_default_reddit_actions())
        src = "get_default_reddit_actions()"
    else:
        if not hasattr(ActionType, "get_default_twitter_actions"):
            raise RuntimeError("get_default_twitter_actions missing")
        base = list(ActionType.get_default_twitter_actions())
        src = "get_default_twitter_actions()"
    n0 = len(base)
    actions = _apply_action_exclusions(base, exclude_names)
    if exclude_names:
        label = f"{src} minus {exclude_names} ({len(actions)}/{n0} actions)"
    else:
        label = f"{src} ({len(actions)} actions)"
    return actions, label


def compute_active_count(
    num_agents: int,
    active_fraction: float,
    max_active_per_step: int | None,
) -> int:
    k = max(1, int(num_agents * active_fraction))
    if max_active_per_step is not None:
        k = min(k, max_active_per_step, num_agents)
    else:
        k = min(k, num_agents)
    return max(1, k)


def pick_active_agent_indices(
    num_agents: int,
    k: int,
    rng: random.Random,
) -> list[int]:
    if k >= num_agents:
        return list(range(num_agents))
    return rng.sample(range(num_agents), k)


def resolve_model_type(model_spec: str, ModelType, provider_name: str):
    """Resolve CAMEL ModelType from enum name or keep provider model id string."""
    spec = (model_spec or "").strip()
    if not spec:
        print(f"ERROR: model spec must be non-empty for provider {provider_name}.")
        sys.exit(1)
    if hasattr(ModelType, spec):
        return getattr(ModelType, spec)
    upper = spec.upper()
    if hasattr(ModelType, upper):
        return getattr(ModelType, upper)
    try:
        return ModelType(spec)
    except ValueError:
        # Keep raw string so CAMEL can treat it as UnifiedModelType.
        return spec


def parse_model_pool(model_pool: str) -> list[tuple[str, str]]:
    """
    Parse --model-pool like:
      "openai:gpt-4o-mini,gemini:gemini-2.5-flash"
    into [("openai","gpt-4o-mini"), ("gemini","gemini-2.5-flash")].
    """
    entries = []
    raw_items = [x.strip() for x in model_pool.split(",") if x.strip()]
    if not raw_items:
        print("ERROR: --model-pool is empty.")
        sys.exit(1)
    for item in raw_items:
        if ":" not in item:
            print(
                f"ERROR: Invalid --model-pool item {item!r}. "
                "Expected format provider:model, e.g. openai:gpt-4o-mini."
            )
            sys.exit(1)
        provider, model_id = item.split(":", 1)
        provider = provider.strip().lower()
        model_id = model_id.strip()
        if provider not in {"openai", "gemini", "anthropic"}:
            print(
                f"ERROR: Unsupported provider {provider!r} in --model-pool. "
                "Supported: openai, gemini, anthropic."
            )
            sys.exit(1)
        if not model_id:
            print(f"ERROR: Missing model id in --model-pool item {item!r}.")
            sys.exit(1)
        entries.append((provider, model_id))
    return entries


def build_seed_step_actions(env, seed_posts: int, ActionType, ManualAction):
    """Manual CREATE_POST actions for the first `seed_posts` agents (by agent id)."""
    if seed_posts <= 0:
        return {}
    agents = list(env.agent_graph.get_agents())
    n = min(seed_posts, len(agents))
    actions = {}
    for i in range(n):
        _, agent = agents[i]
        content = SEED_POST_CONTENTS[i % len(SEED_POST_CONTENTS)]
        actions[agent] = ManualAction(
            action_type=ActionType.CREATE_POST,
            action_args={"content": content},
        )
    return actions


async def main(args):
    if load_dotenv is not None:
        load_dotenv(PROJECT_ROOT / ".env")

    import oasis
    from oasis import ActionType, LLMAction, ManualAction
    from oasis import generate_reddit_agent_graph, generate_twitter_agent_graph
    from camel.models import ModelFactory
    from camel.types import ModelPlatformType, ModelType

    profile_path = resolve_profile_path(args)
    effective_profile_path, selected_count, total_count, temp_path = maybe_limit_profiles(
        profile_path, args.max_users
    )
    db_name = args.db_name or f"oasis_{args.platform}.db"
    db_path = str(PROJECT_ROOT / "data" / db_name)

    if args.fresh_db and os.path.exists(db_path):
        os.remove(db_path)
        print(f"Removed existing database (--fresh-db): {db_path}")

    exclude_names = resolve_exclude_list(args)
    if getattr(args, "no_create_comment", False) and args.platform == "reddit":
        extra = "CREATE_COMMENT"
        if extra not in {x.upper() for x in exclude_names}:
            exclude_names = list(exclude_names) + [extra]
    available_actions, actions_label = resolve_available_actions(
        args.platform, ActionType, exclude_names
    )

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
    if selected_count is not None and total_count is not None:
        print(f"Users:        {selected_count}/{total_count} (using --max-users)")
    print(f"Database:     {db_path}")
    print(f"Steps:        {args.steps}")
    print(f"Actions:      {actions_label}")
    if exclude_names:
        print(
            "              (excluded tools are not offered to the LLM; on Reddit, "
            "REFRESH is dropped by default because it rarely creates interactions.)"
        )
    tool_values = sorted({a.value for a in available_actions})
    print(f"Tool names passed to agents: {tool_values}")
    if args.platform == "reddit" and "refresh" in tool_values:
        print(
            "WARNING: 'refresh' is still in the tool list. Use default exclusions "
            "(omit --full-cookbook-actions) or add --exclude-actions REFRESH."
        )
    print(f"Active fraction: {args.active_fraction}  (max/step: {args.max_active_per_step if args.max_active_per_step is not None else 'none'})")
    print(f"Seed posts:   {args.seed_posts}")
    # Build one model or a cross-provider model pool.
    pool_entries = parse_model_pool(args.model_pool) if args.model_pool else []
    model_specs = pool_entries or (
        [("openai", args.openai_model)]
        if args.llm_provider == "openai"
        else [("gemini", args.gemini_model)]
        if args.llm_provider == "gemini"
        else [("anthropic", args.anthropic_model)]
    )

    required_env = {
        "openai": "OPENAI_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
    }
    for provider, _ in model_specs:
        env_name = required_env[provider]
        if not os.environ.get(env_name):
            print(f"ERROR: Set {env_name} before running ({provider} required).")
            if provider == "openai":
                print('  PowerShell: $env:OPENAI_API_KEY="sk-..."')
            elif provider == "gemini":
                print('  PowerShell: $env:GEMINI_API_KEY="..."')
                print("  Get a key: https://ai.google.dev/gemini-api/docs/api-key")
            else:
                print('  PowerShell: $env:ANTHROPIC_API_KEY="..."')
            sys.exit(1)

    models = []
    llm_lines = []
    for provider, model_spec in model_specs:
        platform = (
            ModelPlatformType.OPENAI if provider == "openai"
            else ModelPlatformType.GEMINI if provider == "gemini"
            else ModelPlatformType.ANTHROPIC
        )
        model_type = resolve_model_type(model_spec, ModelType, provider)
        model_kwargs = {
            "model_platform": platform,
            "model_type": model_type,
        }
        if args.max_output_tokens is not None:
            model_kwargs["model_config_dict"] = {"max_tokens": args.max_output_tokens}

        try:
            backend = ModelFactory.create(**model_kwargs)
        except TypeError:
            if "model_config_dict" in model_kwargs:
                print(
                    "WARNING: This CAMEL version ignores --max-output-tokens. "
                    "Upgrade CAMEL to enable per-call output caps."
                )
                model_kwargs.pop("model_config_dict", None)
            backend = ModelFactory.create(**model_kwargs)

        models.append(backend)
        model_label = model_type.value if hasattr(model_type, "value") else str(model_type)
        llm_lines.append(f"{provider}:{model_label}")

    model = models[0] if len(models) == 1 else models
    if len(llm_lines) == 1:
        print(f"LLM:          {llm_lines[0]}")
    else:
        print(f"LLM pool:     {', '.join(llm_lines)}")

    print("\nGenerating agent graph...")
    agent_graph = await graph_generator(
        profile_path=effective_profile_path,
        model=model,
        available_actions=available_actions,
    )

    print("Creating environment...")
    print(
        f"LLM concurrency (OASIS semaphore): {args.llm_concurrency} "
        "(max parallel provider calls per step; lower reduces RPM bursts)"
    )
    env = oasis.make(
        agent_graph=agent_graph,
        platform=platform_type,
        database_path=db_path,
        semaphore=args.llm_concurrency,
    )

    await env.reset()
    print("Environment reset.")

    rng = random.Random(args.activation_seed)
    all_agents = list(env.agent_graph.get_agents())
    num_agents = len(all_agents)

    if args.seed_posts > 0 and args.start_step == 0:
        seed_actions = build_seed_step_actions(
            env, args.seed_posts, ActionType, ManualAction
        )
        if seed_actions:
            print(f"Seeding feed with {len(seed_actions)} manual post(s)...")
            await env.step(seed_actions)

    k = compute_active_count(num_agents, args.active_fraction, args.max_active_per_step)
    if num_agents > 20 and k >= num_agents:
        print(
            "NOTE: All agents receive an LLM action each step (high API usage). "
            "Consider --active-fraction 0.2–0.4 and/or --max-active-per-step 15."
        )

    if args.start_step > 0:
        print(
            f"Resume mode: skipping RNG draws for completed steps "
            f"[0, {args.start_step - 1}] to preserve activation sequence."
        )
        for _ in range(args.start_step):
            _ = pick_active_agent_indices(num_agents, k, rng)

    print("Starting simulation...\n")

    for step in range(args.start_step, args.steps):
        print(f"  Step {step + 1}/{args.steps}...")
        active_ids = pick_active_agent_indices(num_agents, k, rng)
        active_set = set(active_ids)
        actions = {}
        for agent_id, agent in all_agents:
            if agent_id in active_set:
                actions[agent] = LLMAction()
        await env.step(actions)
        if args.step_delay > 0 and step < args.steps - 1:
            await asyncio.sleep(args.step_delay)

    await env.close()
    if temp_path:
        try:
            os.remove(temp_path)
        except OSError:
            pass
    print(f"\nSimulation complete! Data saved to: {db_path}")
    print("Next step - run the ingestion pipeline:")
    print(f"  python scripts/oasis_to_tgm.py --db-path {db_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run OASIS simulation")
    parser.add_argument(
        "--llm-provider",
        type=str,
        default="openai",
        choices=["openai", "gemini", "anthropic"],
        help=(
            "LLM backend via CAMEL ModelFactory (default: openai). "
            "openai: OPENAI_API_KEY, model from --openai-model (default: gpt-4o-mini). "
            "gemini: GEMINI_API_KEY, model from --gemini-model (default: gemini-2.5-flash). "
            "anthropic: ANTHROPIC_API_KEY, model from --anthropic-model "
            "(default: claude-3-5-haiku-latest)."
        ),
    )
    parser.add_argument(
        "--openai-model",
        type=str,
        default="gpt-4o-mini",
        metavar="MODEL",
        help=(
            "OpenAI model id or CAMEL ModelType name (e.g. gpt-4.1-mini, GPT_4O_MINI). "
            "Only used when --llm-provider openai."
        ),
    )
    parser.add_argument(
        "--gemini-model",
        type=str,
        default="gemini-2.5-flash",
        metavar="MODEL",
        help=(
            "Gemini model id or CAMEL ModelType name (e.g. gemini-2.5-flash, GEMINI_2_5_FLASH). "
            "Only used when --llm-provider gemini."
        ),
    )
    parser.add_argument(
        "--anthropic-model",
        type=str,
        default="claude-3-5-haiku-latest",
        metavar="MODEL",
        help=(
            "Anthropic model id or CAMEL ModelType name (e.g. claude-3-5-haiku-latest). "
            "Only used when --llm-provider anthropic."
        ),
    )
    parser.add_argument(
        "--model-pool",
        type=str,
        default=None,
        metavar="POOL",
        help=(
            "Optional comma-separated provider:model list for random per-call model "
            "scheduling (overrides --llm-provider/--openai-model/--gemini-model/--anthropic-model). "
            "Example: openai:gpt-4o-mini,gemini:gemini-2.5-flash,anthropic:claude-3-5-haiku-latest"
        ),
    )
    parser.add_argument(
        "--platform", type=str, default="reddit", choices=["reddit", "twitter"],
        help="Simulation platform (default: reddit)",
    )
    parser.add_argument(
        "--steps", type=int, default=30,
        help="Number of simulation rounds (default: 30)",
    )
    parser.add_argument(
        "--start-step",
        type=int,
        default=0,
        help=(
            "0-based step index to start from (default: 0). "
            "Use this to resume after interruption, e.g. --steps 100 --start-step 37."
        ),
    )
    parser.add_argument(
        "--profile-path", type=str, default=None,
        help="Path to profile file (Reddit: JSON list; Twitter: CSV for OASIS)",
    )
    parser.add_argument(
        "--db-name", type=str, default=None,
        help="Output database filename under data/ (default: oasis_<platform>.db)",
    )
    parser.add_argument(
        "--max-users", type=int, default=None,
        help="Use only the first N users from the profile file (default: all)",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=None,
        help=(
            "Optional CAMEL max_tokens (OpenAI/Gemini). If set too low, CAMEL treats it as the "
            "whole context budget and warns (system prompt > limit). "
            "Default: omit (provider default). If you set this, use >= 4096."
        ),
    )
    parser.add_argument(
        "--step-delay", type=float, default=1.0,
        help="Seconds to wait between timesteps (default: 1.0). Increase if you see provider rate limits.",
    )
    parser.add_argument(
        "--llm-concurrency",
        type=int,
        default=3,
        help=(
            "Max parallel LLM calls per env.step (OASIS asyncio.Semaphore; default 128 in "
            "upstream would spike RPM). Default: 3. Use 1 to fully serialize calls."
        ),
    )
    parser.add_argument(
        "--active-fraction", type=float, default=0.35,
        help="Fraction of agents that get an LLM action each step (default: 0.35). Use 1.0 for all agents.",
    )
    parser.add_argument(
        "--max-active-per-step", type=int, default=None,
        help="Optional cap on how many agents act per step (in addition to active-fraction).",
    )
    parser.add_argument(
        "--activation-seed", type=int, default=0,
        help="RNG seed for which agents are active each step (default: 0).",
    )
    parser.add_argument(
        "--seed-posts", type=int, default=8,
        help="Number of initial manual CREATE_POST actions after reset (default: 8). Set 0 to disable.",
    )
    parser.add_argument(
        "--fresh-db", action="store_true",
        help="Delete the target SQLite file before running if it exists.",
    )
    parser.add_argument(
        "--full-cookbook-actions",
        action="store_true",
        help="Use unmodified get_default_*_actions() (includes REFRESH on Reddit).",
    )
    parser.add_argument(
        "--exclude-actions",
        type=str,
        default=None,
        metavar="NAMES",
        help=(
            "Comma-separated ActionType names to remove (e.g. REFRESH,TREND). "
            "Default for reddit: REFRESH. Use 'none' for no exclusions. "
            "Ignored when --full-cookbook-actions is set."
        ),
    )
    parser.add_argument(
        "--no-create-comment",
        action="store_true",
        help=(
            "Reddit only: also remove CREATE_COMMENT so agents cannot pick commenting "
            "(use when the model over-selects comments vs likes/posts/follows)."
        ),
    )
    args = parser.parse_args()
    if args.max_output_tokens is not None and args.max_output_tokens <= 0:
        parser.error("--max-output-tokens must be a positive integer.")
    if args.step_delay < 0:
        parser.error("--step-delay must be >= 0.")
    if not (0.0 < args.active_fraction <= 1.0):
        parser.error("--active-fraction must be in (0, 1].")
    if args.llm_concurrency < 1:
        parser.error("--llm-concurrency must be >= 1.")
    if args.start_step < 0:
        parser.error("--start-step must be >= 0.")
    if args.start_step >= args.steps:
        parser.error("--start-step must be < --steps.")
    asyncio.run(main(args))
