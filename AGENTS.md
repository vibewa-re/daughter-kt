# AGENTS.md

Guidelines and invariants to preserve when working on `daughter-kt`.

## Security (Public Discord / IRC Bot)

This codebase is intended to face untrusted users in public Discord servers, DMs, and IRC channels.

- **Pure JVM only:** Do not add JNI/native libraries, `sun.misc.Unsafe`, reflection hacks, subprocess/shell execution, or extra JVM runtime flags.
- **Strict input validation (never trust client-side limits):**
  - Enforce `length in 1..1024`, `temperature.isFinite() && temperature in 0.1..1.6`, `seed in 0..0xFFFFFFFFL`, `prompt.codePointCount <= 256`, and `Translator.MAX_TEXT = 4000` server-side.
  - Keep `expVecF32Split` clamped on both ends (`[-87f, 0f]`) so extreme logits can never overflow exponent bits into negative/NaN weights, and ensure `UNKNOWN` (`＊`, ID `1`) is never emitted.
  - Keep `MarianModel` chunking long sentences at `MAX_SRC_LEN = 128` so unpunctuated inputs cannot trigger quadratic blowup or out-of-bounds access.
- **Safe output rendering:**
  - Discord: strip ISO control chars and Unicode BiDi overrides/isolates (`U+061C`, `U+200E`–`U+200F`, `U+202A`–`U+202E`, `U+2066`–`U+2069`), escape Markdown, set `.setAllowedMentions(emptyList())` on every message/embed (including `/daughter-stats`), clamp all embed fields to Discord limits, never log user prompts, and never leak stack traces to replies.
  - IRC: keep `ircLines` stripping `\r`, `\n`, NUL, CTCP (`\u0001`), and all ISO control characters while respecting UTF-8 byte limits (`maxBytes >= 4`).
- **Bounded memory & abuse resistance:**
  - Keep the bot worker single-threaded with a bounded queue (`ArrayBlockingQueue(20)`).
  - Keep `RateLimiter`, `UsageStats`, and `RerollStore` strictly bounded (LRU/eviction + TTL on rerolls) so high-cardinality spam from many user IDs cannot OOM the process.
  - Keep `RerollStore` locked to the original requester and check allowlist + cooldown on both slash commands and button interactions.
  - Keep `/daughter-whitelist` strictly locked to `ADMIN_USERS` (ephemeral replies only) and fail closed when `WHITELIST_ENABLED=true` with no allowed/admin users.
  - Wipe all touched mutable user-derived buffers (KV caches, scratch activations, `words`, `promptBuf`, `carried`, logits/states, dynamic shortlist entries) in `finally` before returning pooled `DaughterEngine.Session` / `MarianModel.Workspace` instances to their bounded pools.
- **Hardened downloads & container:**
  - `ModelDownloader` must only use pinned HTTPS URLs with `Redirect.NEVER`, strict compressed and decompressed byte caps (anti-gzip-bomb), mandatory SHA-256 verification before atomic file replacement, and zero writes when verified files already exist.
  - Keep the Docker container compatible with `read_only: true`, non-root user, `cap_drop: [ALL]`, `no-new-privileges:true`, and `-Xmx512m` (`mem_limit: 1g`), pre-downloading models at image build time.

## Licensing & Model Weights

- **Repository license:** GNU AGPLv3 ([LICENSE](LICENSE)). Keep `LICENSE`, `translation/MPL.txt`, and `translation/NOTICE.txt` intact.
- **Never commit OpenAI Daughter weights** (`vocab.txt`, `weights.f32le`) into the repository; they have no stated upstream license and must remain externally fetched via `ModelDownloader`.
- **Never commit `.env`** or tokens, and keep git history free of model weights and secrets.

## Performance & Numerical Parity

- Keep both `Daughter.Mode.PAGE` (default, browser-exact FP64 arithmetic in `PageModel.kt` with 4-token batching, no `Math.fma`, left-associative summation, and `Float32Array` log-prob rounding) and `Daughter.Mode.FAST` (fused FP32 AVX2 FMA kernels in `Model.kt`) sharing `DaughterEngine` and `DaughterWeights`.
- Preserve HotSpot C2 SuperWord AVX2 FMA vectorization in `Model.kt` and `MarianModel.kt`:
  - Keep weight matrices transposed as 2D `Array<FloatArray>` (Daughter) or native `int8` 2D `Array<ByteArray>` (Marian) so zero-offset column indexing avoids C2 same-type array aliasing barriers.
  - Keep hot kernels `internal` (not `private` top-level functions called from inner classes) so Kotlin does not emit synthetic `access$` bridge methods, and keep `B4/B3/B2` GEMM variants in small separate methods to avoid C2 OSR deoptimizations.
  - Keep `HARDWARE_FMA` runtime gating in `Model.kt` and `MarianModel.kt` so CPUs/VMs without hardware FMA (e.g., older Xeons or `kvm64`) use native `a * b + c` SIMD fallbacks instead of hitting `Math.fma`'s software `BigDecimal` emulation.
  - Keep `O · V` fusion, Layer 0 precomputed vocabulary tables, exact `bias` row deduplication (`192 KB -> 1.5 KB`), Toeplitz `position.0/1/2` compression (`192 KB -> 1.5 KB`, using zero-offset `System.arraycopy` in `attentionScoresRevU8Fma`), branchless sparse ReLU FFN compaction, 4-token × 2-column FMA batched GEMM, split `expVecF32Split`, early poem-break stopping (`stopAtPoemEnd = !full`), precomputed Marian decoder step-0/layer-0 state, and Marian single-core lockstep batched decoding (`translateSentences`) with per-sentence attention slices and shortlist candidate masking.
- Always verify changes with `./gradlew test installDist`:
  - `Mode.PAGE` must match the browser worker's `reference.tsv` log-probs and seeded samples (including boundary seed `2338`); `Mode.FAST` must stay `< 1e-5` on all 6 `reference.tsv` log-prob vectors and match all 6 seeded reference strings.
  - Translation tests must pass with zero spawned child processes and work on a fresh clone (calling `ModelDownloader.ensureTranslation` before direct `MarianModel.load`).
