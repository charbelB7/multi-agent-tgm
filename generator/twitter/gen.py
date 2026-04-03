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
Twitter/X user profile generation — based on OASIS generator/twitter/gen.py.

The original OASIS Twitter generator uses a RAG pipeline with external CSV data
(complete_user_char.csv, new_stars.csv) that is not publicly available.
See: https://github.com/camel-ai/oasis/blob/main/generator/twitter/gen.py

This script uses the same demographics and topic lists from the OASIS Twitter
generator but substitutes the RAG pipeline with direct LLM profile generation
(same approach as the Reddit generator).

OASIS `generate_twitter_agent_graph` expects a CSV with at least **user_char**,
**username**, and **description** (see https://docs.oasis.camel-ai.org/user_generation/generation).
By default this script writes that CSV. Use `--format json` for a JSON dump of the
same logical fields (for tooling), or for debugging.

Usage (following the OASIS tutorial):
    # Step 1: Set your API key
    #   $env:OPENAI_API_KEY="sk-..."
    #
    # Step 2: Run the script (default: CSV for OASIS)
    python generator/twitter/gen.py
    python generator/twitter/gen.py --num-users 500
    python generator/twitter/gen.py --format json --output data/twitter/user_data_500.json
    python generator/twitter/gen.py --base-url http://localhost:11434/v1 --model llama3 --api-key ollama
"""
import argparse
import csv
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
# Demographics — from OASIS generator/twitter/gen.py
# ============================================================================

genders = ["male", "female", "other"]
p_genders = [0.4, 0.4, 0.2]

ages = ["13-17", "18-24", "25-34", "35-49", "50+"]
p_ages = [0.066, 0.171, 0.385, 0.207, 0.171]

mbtis = [
    "ISTJ", "ISFJ", "INFJ", "INTJ", "ISTP", "ISFP", "INFP", "INTP",
    "ESTP", "ESFP", "ENFP", "ENTP", "ESTJ", "ESFJ", "ENFJ", "ENTJ",
]
p_mbti = [
    0.12625, 0.11625, 0.02125, 0.03125, 0.05125, 0.07125, 0.04625, 0.04125,
    0.04625, 0.06625, 0.07125, 0.03625, 0.10125, 0.11125, 0.03125, 0.03125,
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

countries = ["US", "UK", "Canada", "Australia", "Germany", "Other"]
country_ratio = [0.4833, 0.0733, 0.0697, 0.0416, 0.0306, 0.3016]

other_countries = [
    "Brazil", "France", "Japan", "Mexico", "India", "South Korea",
    "Nigeria", "Argentina", "Indonesia", "Philippines", "Poland",
    "Netherlands", "Sweden", "Turkey", "Egypt", "Chile", "Thailand",
    "Colombia", "Kenya", "Vietnam", "Pakistan", "South Africa",
    "Italy", "Spain", "Portugal", "Greece", "Norway", "Denmark",
    "Finland", "Ireland", "New Zealand", "Singapore", "Malaysia",
]

# Expanded from original 9 topics to 15
topics = [
    "Politics", "Business", "Science & Technology", "Entertainment",
    "Health & Fitness", "Education", "Sports", "Gaming",
    "Music & Film", "Travel & Food", "Fashion & Lifestyle",
    "Environment & Climate", "Memes & Humor", "Art & Design",
    "Crypto & Finance",
]

# ============================================================================
# Behavioral archetypes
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

_behavior_names = [b["name"] for b in BEHAVIOR_TYPES]
_behavior_weights = [b["weight"] for b in BEHAVIOR_TYPES]
_behavior_map = {b["name"]: b["description"] for b in BEHAVIOR_TYPES}


# ============================================================================
# Sampling helpers — from OASIS generator/twitter/gen.py
# ============================================================================

def weighted_random_age():
    """From OASIS gen.py: weighted_random_age()."""
    ranges = []
    for age_range in ages:
        if '+' in age_range:
            start = int(age_range[:-1])
            end = start + 20
        else:
            start, end = map(int, age_range.split('-'))
        ranges.append((start, end))

    total_weight = sum(p_ages)
    rnd = random.uniform(0, total_weight)
    cumulative_weight = 0
    for i, weight in enumerate(p_ages):
        cumulative_weight += weight
        if rnd < cumulative_weight:
            start, end = ranges[i]
            return random.randint(start, end)
    return random.randint(18, 35)


def get_random_country():
    country = random.choices(countries, country_ratio)[0]
    if country == "Other":
        return random.choice(other_countries)
    return country


def get_random_behavior():
    name = random.choices(_behavior_names, _behavior_weights)[0]
    return name, _behavior_map[name]


# ============================================================================
# LLM-powered generation
# ============================================================================

REQUIRED_PROFILE_KEYS = {"realname", "username", "bio", "persona"}

# OASIS reads CSV user_char + description into UserInfo; JSON-only fields must be
# embedded in those strings. Keep bios short (Twitter-like) to limit CAMEL tokens.
TW_BIO_MAX = 160
TW_PERSONA_MAX = 2200


def finalize_twitter_profile_for_oasis(profile: dict) -> None:
    """Embed topics/profession/behavior into persona; trim lengths for OASIS + CAMEL."""
    bits = []
    topics = profile.get("interested_topics") or []
    if topics:
        bits.append("Interests: " + ", ".join(str(t) for t in topics))
    if profile.get("profession"):
        bits.append("Profession: " + str(profile["profession"]))
    if profile.get("behavior_type"):
        bits.append("Behavior mode: " + str(profile["behavior_type"]))
    if bits:
        profile["persona"] = (profile.get("persona") or "").rstrip() + "\n\n" + " | ".join(bits)
    bio = profile.get("bio") or ""
    if len(bio) > TW_BIO_MAX:
        profile["bio"] = bio[: TW_BIO_MAX - 3].rstrip() + "..."
    pers = profile.get("persona") or ""
    if len(pers) > TW_PERSONA_MAX:
        profile["persona"] = pers[: TW_PERSONA_MAX - 3].rstrip() + "..."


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


def get_interested_topics(client, model, mbti, age, gender, country, profession):
    topic_listing = "\n ".join(
        f"{i+1}. {t}" for i, t in enumerate(topics)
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
    indices = data.get("topics", [])
    return [topics[i - 1] for i in indices if isinstance(i, int) and 1 <= i <= len(topics)]


def generate_user_profile(client, model, age, gender, mbti, profession,
                          user_topics, country, behavior_name, behavior_desc):
    prompt = f"""Please generate a Twitter/X user profile based on the provided personal information, including a real name, username (Twitter handle), user bio, and a new user persona. The focus should be on creating a fictional background story and detailed interests based on their hobbies and profession.
 Input:
 age: {age}
 gender: {gender}
 mbti: {mbti}
 profession: {profession}
 country: {country}
 interested topics: {user_topics}
 behavior type: {behavior_name}
 behavior description: {behavior_desc}
 Output:
 {{
 "realname": "str",
 "username": "str (Twitter handle without @)",
 "bio": "str (max 160 chars, Twitter style)",
 "persona": "str (include the behavior tendency naturally in the persona)"
 }}
Requirements:
- Return only one JSON object with exactly the four keys above.
- All values must be plain strings (no nested objects or arrays).
- Username: letters, digits, underscore only; no spaces; do not include @; max 15 characters.
- Bio: at most ~160 characters (Twitter-style).
- Persona: 2–6 sentences; concise voice and how they use the platform.
- Do not use placeholders like "str", empty strings, or template text.
 Ensure the output can be directly parsed to **JSON**, do not output anything else."""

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
    missing = REQUIRED_PROFILE_KEYS - parsed.keys()
    if missing:
        raise ValueError(f"LLM response missing required keys: {missing}")
    # Normalize handle early (batch pass still enforces global uniqueness).
    u = parsed.get("username", "")
    if isinstance(u, str):
        parsed["username"] = normalize_username(u, platform="twitter")
    return parsed


# ============================================================================
# Core generation loop
# ============================================================================

def create_user_profile(client, model):
    max_retries = 5
    for attempt in range(max_retries):
        try:
            gender = random.choices(genders, p_genders)[0]
            age = weighted_random_age()
            mbti = random.choices(mbtis, p_mbti)[0]
            country = get_random_country()
            profession = random.choices(professions, p_professions)[0]
            behavior_name, behavior_desc = get_random_behavior()

            user_topics = get_interested_topics(
                client, model, mbti, age, gender, country, profession,
            )
            if not user_topics:
                user_topics = random.sample(topics, k=2)

            profile = generate_user_profile(
                client, model, age, gender, mbti, profession,
                user_topics, country, behavior_name, behavior_desc,
            )
            profile['age'] = age
            profile['gender'] = gender
            profile['mbti'] = mbti
            profile['country'] = country
            profile['profession'] = profession
            profile['interested_topics'] = user_topics
            profile['behavior_type'] = behavior_name
            finalize_twitter_profile_for_oasis(profile)
            return profile

        except Exception as e:
            print(f"  Attempt {attempt + 1}/{max_retries} failed: {e}")
            if attempt == max_retries - 1:
                behavior_name, _ = get_random_behavior()
                fb = {
                    "realname": f"User {random.randint(1000, 9999)}",
                    "username": normalize_username(
                        f"user_{random.randint(100000, 999999)}",
                        platform="twitter",
                    ),
                    "bio": "Twitter user",
                    "persona": f"A {age}-year-old {gender} from {country}.",
                    "age": age, "gender": gender, "mbti": mbti,
                    "country": country, "profession": profession,
                    "interested_topics": random.sample(topics, k=2),
                    "behavior_type": behavior_name,
                }
                finalize_twitter_profile_for_oasis(fb)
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
            user = future.result()
            if user:
                user_data.append(user)
            elapsed = datetime.now() - start_time
            if (i + 1) % 10 == 0 or (i + 1) == n:
                print(f"Generated {i+1}/{n} user profiles. "
                      f"Time elapsed: {elapsed}")
    adjusted = ensure_unique_usernames(user_data, platform="twitter")
    if adjusted:
        print(f"  Usernames normalized / made unique: {adjusted} profile(s) updated")
    return user_data


def save_user_data_json(user_data, filename):
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(user_data, f, ensure_ascii=False, indent=2)


def save_user_data_csv(user_data, filename):
    """Write OASIS-compatible Twitter CSV (user_char, username, description required by oasis)."""
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["user_id", "name", "username", "user_char", "description"]
    with open(filename, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for i, u in enumerate(user_data):
            bio = (u.get("bio") or "").strip()
            persona = (u.get("persona") or "").strip()
            w.writerow({
                "user_id": 100_000 + i,
                "name": (u.get("realname") or "").strip(),
                "username": (u.get("username") or "").strip(),
                "user_char": bio[:2000] if bio else persona[:500],
                "description": persona[:4000] if persona else bio[:2000],
            })


def print_summary(user_data, output_path):
    btype_counts = Counter(u.get("behavior_type", "unknown") for u in user_data)
    print(f"\nGenerated {len(user_data)} user profiles and saved to {output_path}")
    print("Behavior distribution:")
    for btype, count in btype_counts.most_common():
        print(f"  {btype:18s} {count:4d} ({100 * count / len(user_data):.1f}%)")
    print("\nNext step - run the simulation (CSV is auto-detected under data/twitter/):")
    print("  .venv\\Scripts\\python.exe scripts/run_oasis_simulation.py "
          f"--platform twitter --profile-path {output_path} --steps 30 "
          "--active-fraction 0.35 --seed-posts 8")


# ============================================================================
# CLI entry point
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate Twitter/X user profiles for OASIS simulation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Note: The original OASIS Twitter generator uses a RAG pipeline with
complete_user_char.csv (not publicly available). This script substitutes
direct LLM generation with Twitter-specific demographics instead.

Examples:
  # OpenAI (default, ~$0.30 for 200 users with gpt-4o-mini):
  python generator/twitter/gen.py

  # Local Ollama (free):
  python generator/twitter/gen.py --base-url http://localhost:11434/v1 --model llama3 --api-key ollama --workers 1

  # Groq free tier:
  python generator/twitter/gen.py --base-url https://api.groq.com/openai/v1 --model llama-3.1-8b-instant --api-key gsk_...
""",
    )
    parser.add_argument("--num-users", "-n", type=int, default=200,
                        help="Target user number (default: 200)")
    parser.add_argument(
        "--format", choices=["csv", "json"], default="csv",
        help="Output format: csv (OASIS default) or json (default: csv)",
    )
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Output path (default: data/twitter/user_data_<N>.csv or .json)")
    parser.add_argument("--model", type=str, default="gpt-4o-mini",
                        help="LLM model name (default: gpt-4o-mini)")
    parser.add_argument("--base-url", type=str, default=None,
                        help="OpenAI-compatible API base URL (for Ollama, Groq, etc.)")
    parser.add_argument("--api-key", type=str, default=None,
                        help="API key (default: OPENAI_API_KEY env var)")
    parser.add_argument("--workers", type=int, default=20,
                        help="Parallel workers (default: 20, use 1 for local models)")
    return parser.parse_args()


if __name__ == "__main__":
    try:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    except ImportError:
        pass

    args = parse_args()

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
    out_fmt = args.format
    if args.output:
        low = args.output.lower()
        if low.endswith(".json"):
            out_fmt = "json"
        elif low.endswith(".csv"):
            out_fmt = "csv"
    ext = ".csv" if out_fmt == "csv" else ".json"
    output_path = args.output or str(
        PROJECT_ROOT / "data" / "twitter" / f"user_data_{N}{ext}"
    )

    print(f"Model:     {model}")
    print(f"Endpoint:  {base_url or 'https://api.openai.com/v1 (default)'}")
    print(f"Users:     {N}")
    print(f"Workers:   {args.workers}")
    print(f"Format:    {out_fmt}")
    print(f"Output:    {output_path}")
    print()

    user_data = generate_user_data(client, model, N, args.workers)
    if out_fmt == "csv":
        save_user_data_csv(user_data, output_path)
    else:
        save_user_data_json(user_data, output_path)
    print_summary(user_data, output_path)
