# daughter-kt

Pure-Kotlin port of [Daughter](https://cdn.openai.com/ctf-cdn/daughter-poetry-sampler/ee89db84-2c67-4b71-8e74-06f09fb077b5/index.html),
a tiny character-level model of Traditional Chinese poetry, with native local English ↔ Traditional Chinese
translation directly on the JVM.

Needs **JDK 21+** (the Docker image runs on **JDK 25 LTS**). Models are downloaded automatically on first run into `~/.cache/daughter`
(override with `DAUGHTER_MODEL_DIR` and `TRANSLATION_DIR`).

```sh
./daughter                      # interactive; downloads models on first run
./daughter the moon tonight     # one poem
./daughter --download           # pre-download models only
```

## As a library

```sh
./gradlew test publishToMavenLocal
```

```kotlin
// implementation("local.daughter:daughter:1.0.0") from mavenLocal()
val translator = Translator()
translator.start()
val daughter = BilingualDaughter(Daughter.load(), translator)
daughter.generate("my old cat").englishLines().forEach(::println)
```

`Daughter` works on its own if you only need Traditional Chinese.

`Daughter.load()` defaults to `Daughter.Mode.PAGE`. It follows the original sampler's
order of operations, using doubles until the log probabilities are rounded to floats.
For a seeded comparison, use the same Chinese prompt, poem prefix, length, temperature
and seed, then compare `Daughter.generate(...).text` before trimming or translation.
Different JavaScript engines and JVMs can round exponential and logarithm results differently.

Use `Daughter.load(Daughter.Mode.FAST)` for the faster fused FP32 implementation.
It can choose a different character for the same seed. Each instance loads one mode.

## Discord bot

Supports both server installs and user installs (servers, DMs, and group chats):

- `/daughter [prompt]` — write a poem from an English or Chinese opening line (or leave blank for a surprise), with a **Reroll** button and optional settings: `temperature` (`0.1`–`1.6`), `length` (`1`–`1024`), `seed` (`0`–`4294967295`), `language` (`both` / `chinese` / `english`), `new_poem`, `full`, and `ephemeral`.
- `/daughter-stats [ephemeral]` — total poems, tokens in/out, and top users by most tokens in/out.
- `/daughter-whitelist [enabled]` — admin-only status check or live toggle for the user whitelist.

### Setup

1. In the [Discord Developer Portal](https://discord.com/developers/applications), create an application.
   Under **Installation**, enable **Guild Install** and/or **User Install**. Under **Bot**, copy the token.
2. `cp .env.example .env && chmod 600 .env`, then fill in `DISCORD_TOKEN` and `ALLOWED_USERS` (comma-separated Discord user IDs, or `*` for open access). Optionally set `WHITELIST_ENABLED`, `ADMIN_USERS`, and `USER_COOLDOWN_SECONDS` (default `3`).
3. `docker compose up -d --build`
4. `docker compose logs` prints the user-install and server-install links.

After changing `.env`, run `docker compose up -d` again.

## License & Credits

- **Code:** GNU AGPLv3 — see [LICENSE](LICENSE).
- **Translation models:** Mozilla Firefox Translations (`zh-en` and `en-zh`) under MPL 2.0 — see [translation/NOTICE.txt](translation/NOTICE.txt) and [translation/MPL.txt](translation/MPL.txt).
- **Daughter weights:** downloaded on demand from the upstream [Daughter page](https://cdn.openai.com/ctf-cdn/daughter-poetry-sampler/ee89db84-2c67-4b71-8e74-06f09fb077b5/index.html) (not redistributed in this repository).
