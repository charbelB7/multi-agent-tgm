# =========== Copyright 2023 @ CAMEL-AI.org. All Rights Reserved. ===========
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =========== Copyright 2023 @ CAMEL-AI.org. All Rights Reserved. ===========
"""
Reddit user profile generation — based on OASIS generator/reddit/user_generate.py.

Original OASIS version: https://github.com/camel-ai/oasis/blob/main/generator/reddit/user_generate.py
Extended with expanded topics, behavioral archetypes, and support for any
OpenAI-compatible endpoint (Ollama, Groq, Together, etc.).

Usage (following the OASIS tutorial):
    # Step 1: Set your API key
    #   $env:OPENAI_API_KEY="sk-..."
    #
    # Step 2: Change N and output_path below, or use CLI args
    #
    # Step 3: Run the script
    python generator/reddit/user_generate.py
    python generator/reddit/user_generate.py --num-users 500
    python generator/reddit/user_generate.py --base-url http://localhost:11434/v1 --model llama3 --api-key ollama
"""
import argparse
import json
import os
import random
import re
import time
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from generator.username_uniqueness import ensure_unique_usernames, normalize_username

# ============================================================================
# Demographics — from OASIS generator/reddit/user_generate.py
# Source: Pew Research Center / https://explodingtopics.com/blog/reddit-users
# ============================================================================

gender_ratio = [0.351, 0.636]
genders = ['female', 'male']

age_ratio = [0.44, 0.31, 0.11, 0.03, 0.11]
age_groups = ['18-29', '30-49', '50-64', '65-100', 'underage']

p_mbti = [
    0.12625, 0.11625, 0.02125, 0.03125, 0.05125, 0.07125, 0.04625, 0.04125,
    0.04625, 0.06625, 0.07125, 0.03625, 0.10125, 0.11125, 0.03125, 0.03125,
]
mbti_types = [
    "ISTJ", "ISFJ", "INFJ", "INTJ", "ISTP", "ISFP", "INFP", "INTP",
    "ESTP", "ESFP", "ENFP", "ENTP", "ESTJ", "ESFJ", "ENFJ", "ENTJ",
]

country_ratio = [0.4833, 0.0733, 0.0697, 0.0416, 0.0306, 0.3016]
countries = ["US", "UK", "Canada", "Australia", "Germany", "Other"]

other_countries = [
    "Brazil", "France", "Japan", "Mexico", "India", "South Korea",
    "Nigeria", "Argentina", "Indonesia", "Philippines", "Poland",
    "Netherlands", "Sweden", "Turkey", "Egypt", "Chile", "Thailand",
    "Colombia", "Kenya", "Vietnam", "Pakistan", "South Africa",
    "Italy", "Spain", "Portugal", "Greece", "Norway", "Denmark",
    "Finland", "Ireland", "New Zealand", "Singapore", "Malaysia",
]

p_professions = [1 / 16] * 16
professions = [
    "Agriculture, Food & Natural Resources", "Architecture & Construction",
    "Arts, Audio/Video Technology & Communications",
    "Business Management & Administration", "Education & Training", "Finance",
    "Government & Public Administration", "Health Science",
    "Hospitality & Tourism", "Human Services", "Information Technology",
    "Law, Public Safety, Corrections & Security", "Manufacturing", "Marketing",
    "Science, Technology, Engineering & Mathematics",
    "Transportation, Distribution & Logistics",
]

# Expanded from original 7 topics to 15
topic_dict = {
    '1': 'Economics',
    '2': 'Information Technology',
    '3': 'Culture & Society',
    '4': 'General News',
    '5': 'Politics',
    '6': 'Business',
    '7': 'Fun & Memes',
    '8': 'Gaming',
    '9': 'Sports',
    '10': 'Science',
    '11': 'Music & Film',
    '12': 'Food & Cooking',
    '13': 'Fitness & Health',
    '14': 'Travel',
    '15': 'Environment & Climate',
}

# ============================================================================
# Behavioral archetypes — weighted to reflect realistic user composition
# ============================================================================

BEHAVIOR_TYPES = [
    {
        "name": "active_poster",
        "weight": 0.15,
        "description": (
            "You are a highly active user who loves creating original content. "
            "You post frequently, share your opinions openly, and enjoy starting "
            "conversations. You rarely just scroll past — you prefer to contribute."
        ),
    },
    {
        "name": "lurker",
        "weight": 0.35,
        "description": (
            "You are a quiet observer who mostly reads and browses content without "
            "engaging. You occasionally like a post that resonates with you, but you "
            "rarely comment or create posts yourself. You prefer consuming over producing."
        ),
    },
    {
        "name": "engager",
        "weight": 0.25,
        "description": (
            "You are an active commenter and reactor. You don't post original content "
            "often, but you frequently like, comment on, and repost content from others. "
            "You enjoy participating in discussions and showing support."
        ),
    },
    {
        "name": "curator",
        "weight": 0.10,
        "description": (
            "You are selective about what you engage with. You follow many accounts "
            "but only interact with high-quality content. When you do post, it's "
            "thoughtful and well-crafted. You repost interesting finds for your followers."
        ),
    },
    {
        "name": "provocateur",
        "weight": 0.08,
        "description": (
            "You enjoy stirring up debate and playing devil's advocate. You post "
            "controversial takes, challenge popular opinions, and enjoy heated "
            "discussions. You're not necessarily mean, but you like pushing buttons."
        ),
    },
    {
        "name": "socializer",
        "weight": 0.07,
        "description": (
            "You use social media primarily to connect with people. You follow many "
            "users, comment supportively, and enjoy building relationships. You're "
            "friendly, encouraging, and quick to welcome new people."
        ),
    },
]

# Same archetypes, reweighted for simulations where you want more posts/comments/likes.
BEHAVIOR_TYPES_HIGH_ENGAGEMENT = [
    {**b, "weight": w}
    for b, w in zip(
        BEHAVIOR_TYPES,
        [0.20, 0.18, 0.30, 0.10, 0.11, 0.11],
    )
]

ACTIVE_BEHAVIOR_TYPES = BEHAVIOR_TYPES
_behavior_names: list[str] = []
_behavior_weights: list[float] = []
_behavior_map: dict[str, str] = {}


def _sync_behavior_sampling() -> None:
    global _behavior_names, _behavior_weights, _behavior_map
    _behavior_names = [b["name"] for b in ACTIVE_BEHAVIOR_TYPES]
    _behavior_weights = [b["weight"] for b in ACTIVE_BEHAVIOR_TYPES]
    _behavior_map = {b["name"]: b["description"] for b in ACTIVE_BEHAVIOR_TYPES}


def set_behavior_profile(name: str) -> None:
    """Switch archetype weights (default vs denser interaction graphs)."""
    global ACTIVE_BEHAVIOR_TYPES
    if name == "high_engagement":
        ACTIVE_BEHAVIOR_TYPES = BEHAVIOR_TYPES_HIGH_ENGAGEMENT
    else:
        ACTIVE_BEHAVIOR_TYPES = BEHAVIOR_TYPES
    _sync_behavior_sampling()


_sync_behavior_sampling()


# ============================================================================
# Sampling helpers — from OASIS generator/reddit/user_generate.py
# ============================================================================

def get_random_gender():
    return random.choices(genders, gender_ratio)[0]


def get_random_age():
    group = random.choices(age_groups, age_ratio)[0]
    if group == 'underage':
        return random.randint(10, 17)
    elif group == '18-29':
        return random.randint(18, 29)
    elif group == '30-49':
        return random.randint(30, 49)
    elif group == '50-64':
        return random.randint(50, 64)
    else:
        return random.randint(65, 100)


def get_random_mbti():
    return random.choices(mbti_types, p_mbti)[0]


def get_random_country():
    country = random.choices(countries, country_ratio)[0]
    if country == "Other":
        return random.choice(other_countries)
    return country


def get_random_profession():
    return random.choices(professions, p_professions)[0]


def get_random_behavior():
    name = random.choices(_behavior_names, _behavior_weights)[0]
    return name, _behavior_map[name]


# ============================================================================
# LLM-powered generation — adapted from OASIS with expanded topics + archetypes
# ============================================================================

REQUIRED_PROFILE_KEYS = {"realname", "username", "bio", "persona"}

# OASIS `generate_reddit_agent_graph` only forwards persona, bio, username, and a few
# demographics — not interested_topics / profession / behavior_type. Those must live
# inside persona (or bio) or they never reach the LLM. Keep lengths bounded for CAMEL.
PERSONA_MAX_CHARS = 2800
BIO_MAX_CHARS = 500


def finalize_profile_for_oasis(profile: dict) -> None:
    """Embed structured fields into text OASIS reads; trim overly long strings."""
    topics = profile.get("interested_topics") or []
    prof = profile.get("profession")
    beh = profile.get("behavior_type")
    bits = []
    if topics:
        bits.append("Interests: " + ", ".join(str(t) for t in topics))
    if prof:
        bits.append("Profession: " + str(prof))
    if beh:
        bits.append("Behavior mode: " + str(beh))
    if bits:
        suffix = "\n\n" + " | ".join(bits)
        profile["persona"] = (profile.get("persona") or "").rstrip() + suffix

    bio = profile.get("bio") or ""
    if len(bio) > BIO_MAX_CHARS:
        profile["bio"] = bio[: BIO_MAX_CHARS - 3].rstrip() + "..."

    pers = profile.get("persona") or ""
    if len(pers) > PERSONA_MAX_CHARS:
        profile["persona"] = pers[: PERSONA_MAX_CHARS - 3].rstrip() + "..."


FALLBACK_FIRST_NAMES = [
    "Alex", "Jordan", "Taylor", "Morgan", "Casey", "Riley", "Avery", "Cameron",
    "Jamie", "Sam", "Drew", "Skyler", "Quinn", "Devon", "Reese",
]
FALLBACK_LAST_NAMES = [
    "Parker", "Nguyen", "Patel", "Garcia", "Kim", "Smith", "Johnson", "Brown",
    "Wilson", "Khan", "Lopez", "Martin", "Clark", "Davis", "Miller",
]
FALLBACK_HANDLE_PARTS = [
    "atlas", "pixel", "civic", "orbit", "nomad", "echo", "ember", "horizon",
    "maple", "nova", "prism", "sage", "summit", "trail", "vertex",
]


def _normalize_profile_text(value):
    if isinstance(value, str):
        text = value.strip()
    else:
        text = json.dumps(value, ensure_ascii=False).strip()
    text = re.sub(r"\s+", " ", text)
    return text


def _looks_like_placeholder(text):
    lowered = text.lower().strip(" .,:;!?'\"`()[]{}")
    placeholder_tokens = {
        "str", "string", "placeholder", "realname", "username", "bio",
        "persona", "n/a", "none", "null",
    }
    return (not lowered) or (lowered in placeholder_tokens)


def _contains_bad_artifacts(text):
    bad_markers = (
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|",
        "|>",
        "```",
    )
    lowered = text.lower()
    return any(marker in lowered for marker in bad_markers)


def _looks_like_json_blob(text):
    stripped = text.strip()
    if (stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    ):
        return True
    if "{\"" in stripped or "\"}" in stripped or "\":" in stripped:
        return True
    return False


def sanitize_profile_payload(parsed):
    missing = REQUIRED_PROFILE_KEYS - parsed.keys()
    if missing:
        raise ValueError(f"LLM response missing required keys: {missing}")

    cleaned = {}
    for key in ("realname", "username", "bio", "persona"):
        value = parsed[key]
        if not isinstance(value, str):
            raise ValueError(f"LLM response must use string values for '{key}'")

        text = _normalize_profile_text(value)
        if _looks_like_placeholder(text):
            raise ValueError(f"LLM response contains placeholder for '{key}'")
        if _contains_bad_artifacts(text):
            raise ValueError(f"LLM response contains malformed artifacts in '{key}'")
        if key == "persona" and _looks_like_json_blob(text):
            raise ValueError("LLM response persona looks like JSON blob, not prose")
        if key in {"bio", "persona"} and len(text) < 24:
            raise ValueError(f"LLM response too short for '{key}'")
        if key in {"realname", "username"} and len(text) < 3:
            raise ValueError(f"LLM response too short for '{key}'")
        cleaned[key] = text

    return cleaned


def create_chat_completion_with_backoff(
    client,
    *,
    model,
    messages,
    temperature,
    response_format=None,
    max_retries=8,
):
    delay = 1.0
    for attempt in range(max_retries):
        try:
            kwargs = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
            }
            if response_format is not None:
                kwargs["response_format"] = response_format
            return client.chat.completions.create(**kwargs)
        except Exception as e:
            text = str(e)
            is_rate_limited = ("429" in text) or ("rate limit" in text.lower())
            if attempt == max_retries - 1:
                raise
            if is_rate_limited:
                wait = delay
                m = re.search(r"try again in (\d+)s", text.lower())
                if m:
                    wait = max(wait, float(m.group(1)))
                print(
                    f"  Rate limited (attempt {attempt + 1}/{max_retries}), "
                    f"sleeping {wait:.1f}s..."
                )
                time.sleep(wait)
                delay = min(delay * 2, 30.0)
            else:
                time.sleep(0.5)


def build_fallback_identity():
    first = random.choice(FALLBACK_FIRST_NAMES)
    last = random.choice(FALLBACK_LAST_NAMES)
    realname = f"{first} {last}"
    handle = (
        f"{first.lower()}{random.choice(FALLBACK_HANDLE_PARTS)}"
        f"{random.randint(10, 99)}"
    )
    return realname, handle


def get_interested_topics(client, model, mbti, age, gender, country, profession):
    topic_listing = "\n ".join(
        f"{k}. {v}" for k, v in topic_dict.items()
    )
    prompt = f"""Based on the provided personality traits, age, gender and profession, please select 2-3 topics of interest from the given list.
 Input:
 Personality Traits: {mbti}
 Age: {age}
 Gender: {gender}
 Country: {country}
 Profession: {profession}
 Available Topics:
 {topic_listing}
 Output a JSON object with this exact structure:
 {{"topics": [<2 or 3 topic numbers from the list above>]}}
 Return only valid JSON. Do not include any explanation."""

    response = create_chat_completion_with_backoff(
        client,
        model=model,
        messages=[{"role": "system", "content": prompt}],
        temperature=0.7,
        response_format={"type": "json_object"},
    )
    data = json.loads(response.choices[0].message.content.strip())
    return data.get("topics", [])


def generate_user_profile(client, model, age, gender, mbti, profession, topics,
                          behavior_name, behavior_desc):
    prompt = f"""Please generate a social media user profile based on the provided personal information, including a real name, username, user bio, and a new user persona. The focus should be on creating a fictional background story and detailed interests based on their hobbies and profession.
 Input:
 age: {age}
 gender: {gender}
 mbti: {mbti}
 profession: {profession}
 interested topics: {topics}
 behavior type: {behavior_name}
 behavior description: {behavior_desc}
 Output:
 {{
 "realname": "str",
 "username": "str",
 "bio": "str",
 "persona": "str (include the behavior tendency naturally in the persona)"
 }}
Requirements:
- Return only one JSON object with exactly the four keys above.
- All values must be plain strings (no nested objects or arrays).
- Username: letters, digits, underscore only; no spaces; max 20 characters (Reddit-style).
- Bio: one or two short sentences (profile blurb).
- Persona: 2–5 sentences on voice, opinions, and how they use Reddit (concise; avoid huge paragraphs).
- Do not use placeholders like "str", empty strings, or template text.
- Do not include markdown, code fences, XML tags, or system tokens.
Ensure the output can be directly parsed to JSON, do not output anything else."""

    response = create_chat_completion_with_backoff(
        client,
        model=model,
        messages=[{"role": "system", "content": prompt}],
        temperature=0.9,
        response_format={"type": "json_object"},
    )
    raw = response.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    parsed = json.loads(raw)
    cleaned = sanitize_profile_payload(parsed)
    u = cleaned.get("username", "")
    if isinstance(u, str):
        cleaned["username"] = normalize_username(u, platform="reddit")
    return cleaned


def index_to_topics(index_lst):
    result = []
    for index in index_lst:
        topic = topic_dict.get(str(index))
        if topic:
            result.append(topic)
    return result


# ============================================================================
# Core generation loop — from OASIS, with retry cap and archetype support
# ============================================================================

def create_user_profile(client, model):
    max_retries = 5
    for attempt in range(max_retries):
        try:
            gender = get_random_gender()
            age = get_random_age()
            mbti = get_random_mbti()
            country = get_random_country()
            profession = get_random_profession()
            behavior_name, behavior_desc = get_random_behavior()

            topic_index_lst = get_interested_topics(
                client, model, mbti, age, gender, country, profession,
            )
            topics = index_to_topics(topic_index_lst)
            if not topics:
                topics = random.sample(list(topic_dict.values()), k=2)

            profile = generate_user_profile(
                client, model, age, gender, mbti, profession, topics,
                behavior_name, behavior_desc,
            )
            profile['age'] = age
            profile['gender'] = gender
            profile['mbti'] = mbti
            profile['country'] = country
            profile['profession'] = profession
            profile['interested_topics'] = topics
            profile['behavior_type'] = behavior_name
            finalize_profile_for_oasis(profile)
            return profile

        except Exception as e:
            print(f"  Attempt {attempt + 1}/{max_retries} failed: {e}")
            if attempt == max_retries - 1:
                behavior_name, _ = get_random_behavior()
                realname, username = build_fallback_identity()
                username = normalize_username(username, platform="reddit")
                fb = {
                    "realname": realname,
                    "username": username,
                    "bio": "Reddit user interested in various topics",
                    "persona": f"A {age}-year-old {gender} from {country}.",
                    "age": age, "gender": gender, "mbti": mbti,
                    "country": country, "profession": profession,
                    "interested_topics": random.sample(list(topic_dict.values()), k=2),
                    "behavior_type": behavior_name,
                }
                finalize_profile_for_oasis(fb)
                return fb


def generate_user_data(client, model, n, max_workers=20):
    user_data = []
    start_time = datetime.now()
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(create_user_profile, client, model)
            for _ in range(n)
        ]
        for i, future in enumerate(as_completed(futures)):
            profile = future.result()
            user_data.append(profile)
            elapsed_time = datetime.now() - start_time
            if (i + 1) % 10 == 0 or (i + 1) == n:
                print(f"Generated {i+1}/{n} user profiles. "
                      f"Time elapsed: {elapsed_time}")
    adjusted = ensure_unique_usernames(user_data, platform="reddit")
    if adjusted:
        print(f"  Usernames normalized / made unique: {adjusted} profile(s) updated")
    return user_data


def save_user_data(user_data, filename):
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(user_data, f, ensure_ascii=False, indent=2)


def print_summary(user_data, output_path):
    btype_counts = Counter(u.get("behavior_type", "unknown") for u in user_data)
    print(f"\nGenerated {len(user_data)} user profiles and saved to {output_path}")
    print("Behavior distribution:")
    for btype, count in btype_counts.most_common():
        print(f"  {btype:18s} {count:4d} ({100 * count / len(user_data):.1f}%)")
    print("\nNext step - OASIS uses get_default_reddit_actions(); throttle LLM load with:")
    print("  .venv\\Scripts\\python.exe scripts/run_oasis_simulation.py "
          f"--platform reddit --profile-path {output_path} --steps 30 "
          "--active-fraction 0.35 --seed-posts 8 --step-delay 0.5")


# ============================================================================
# CLI entry point
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate Reddit user profiles for OASIS simulation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # OpenAI (default, ~$0.30 for 200 users with gpt-4o-mini):
  python generator/reddit/user_generate.py

  # Local Ollama (free):
  python generator/reddit/user_generate.py --base-url http://localhost:11434/v1 --model llama3 --api-key ollama --workers 1

  # Groq free tier:
  python generator/reddit/user_generate.py --base-url https://api.groq.com/openai/v1 --model llama-3.1-8b-instant --api-key gsk_...

  # Together.ai:
  python generator/reddit/user_generate.py --base-url https://api.together.xyz/v1 --model meta-llama/Llama-3-8b-chat-hf --api-key ...
""",
    )
    parser.add_argument("--num-users", "-n", type=int, default=200,
                        help="Target user number (default: 200)")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Output JSON path (default: data/reddit/user_data_<N>.json)")
    parser.add_argument("--model", type=str, default="gpt-4o-mini",
                        help="LLM model name (default: gpt-4o-mini)")
    parser.add_argument("--base-url", type=str, default=None,
                        help="OpenAI-compatible API base URL (for Ollama, Groq, etc.)")
    parser.add_argument("--api-key", type=str, default=None,
                        help="API key (default: OPENAI_API_KEY env var)")
    parser.add_argument("--workers", type=int, default=20,
                        help="Parallel workers (default: 20, use 1 for local models)")
    parser.add_argument(
        "--interaction-profile",
        choices=["default", "high_engagement"],
        default="default",
        help="Archetype mix: default (realistic) or high_engagement (more posters/commenters)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    try:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    except ImportError:
        pass

    args = parse_args()

    set_behavior_profile(
        "high_engagement" if args.interaction_profile == "high_engagement" else "default"
    )

    api_key = args.api_key or os.environ.get("GROQ_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: No API key found.")
        print("  Add  GROQ_API_KEY=gsk_...  to generator/.env")
        print("  Or set $env:GROQ_API_KEY / $env:OPENAI_API_KEY in your shell.")
        sys.exit(1)

    base_url = args.base_url
    model = args.model
    if not base_url and not args.api_key and os.environ.get("GROQ_API_KEY"):
        base_url = "https://api.groq.com/openai/v1"
        if model == "gpt-4o-mini":
            model = "llama-3.3-70b-versatile"

    client_kwargs = {"api_key": api_key}
    if base_url:
        client_kwargs["base_url"] = base_url
    client = OpenAI(**client_kwargs)

    N = args.num_users
    output_path = args.output or str(
        PROJECT_ROOT / "data" / "reddit" / f"user_data_{N}.json"
    )

    print(f"Model:     {model}")
    print(f"Endpoint:  {base_url or 'https://api.openai.com/v1 (default)'}")
    print(f"Users:     {N}")
    print(f"Workers:   {args.workers}")
    print(f"Profile:   {args.interaction_profile}")
    print(f"Output:    {output_path}")
    print()

    user_data = generate_user_data(client, model, N, args.workers)
    save_user_data(user_data, output_path)
    print_summary(user_data, output_path)
