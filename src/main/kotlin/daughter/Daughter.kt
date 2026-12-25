package daughter

import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.ThreadLocalRandom

private const val MIN_POEM = 16

/**
 * Daughter, a small character-level model of Traditional Chinese poetry.
 *
 * Load it once and share it: [generate] is safe to call from several threads. It is blocking,
 * CPU-bound work, so call it off the thread that reads your IRC socket.
 *
 * ```
 * val daughter = Daughter.load()
 * daughter.generate("今夜的月").ircLines().forEach { bot.say(channel, it) }
 * ```
 */
public class Daughter private constructor(private val model: DaughterEngine) {
    /** PAGE follows the browser arithmetic. FAST uses the original fused FP32 kernels. */
    public enum class Mode { PAGE, FAST }

    /** The 384 characters the model can read and write. `~` marks a new poem. */
    public val vocabulary: Set<String> = model.characters.toSet()

    /** Characters of [text] the model does not know. It reads each of them as `＊`. */
    public fun unknownCharacters(text: String): Set<String> {
        val unknown = LinkedHashSet<String>()
        var i = 0
        while (i < text.length) {
            val cp = text.codePointAt(i)
            if (!model.knows(cp)) unknown.add(String(Character.toChars(cp)))
            i += Character.charCount(cp)
        }
        return unknown
    }

    /**
     * Continues [prompt]; a blank prompt starts a new poem. Defaults match the web page.
     *
     * @param length number of new characters, 1 to 1024.
     * @param temperature randomness, 0.1 to 1.6. Lower repeats itself, higher rambles.
     * @param seed 0 to 4294967295. Use [Mode.PAGE] to follow the original sampler.
     * @param newPoem put `~` before the prompt, so it is read as the opening of a poem.
     */
    public fun generate(
        prompt: String = "",
        length: Int = 80,
        temperature: Double = 0.85,
        seed: Long = ThreadLocalRandom.current().nextLong(1L shl 32),
        newPoem: Boolean = true,
    ): Completion = generateCompletion(prompt, length, temperature, seed, newPoem, stopAtPoemEnd = false)

    internal fun generateCompletion(
        prompt: String,
        length: Int,
        temperature: Double,
        seed: Long,
        newPoem: Boolean,
        stopAtPoemEnd: Boolean,
    ): Completion {
        validateRequest(prompt, length, temperature, seed)

        val opening = if (newPoem && !prompt.startsWith("~")) "~$prompt" else prompt
        val initial = opening.ifEmpty { "~" }
        var rngState = seed.toInt()
        val text = StringBuilder(length)
        val allBmp = model.allBmp
        val charTable = model.charTable
        val characters = model.characters

        model.withContext { context ->
            context.write(initial)
            for (n in 1..length) {
                rngState += 0x6D2B79F5
                var z = (rngState xor (rngState ushr 15)) * (1 or rngState)
                z = z xor (z + (z xor (z ushr 7)) * (61 or z))
                val draw01 = ((z xor (z ushr 14)).toLong() and 0xFFFFFFFFL) * (1.0 / 4294967296.0)
                val word = context.sampleNext(temperature, draw01)
                if (allBmp) text.append(charTable[word]) else text.append(characters[word])
                // Completion.poem searches from UTF-16 index MIN_POEM, even for custom vocabularies.
                if (stopAtPoemEnd && text.length > MIN_POEM && text.last() == '~') break
                if (n < length) context.write(word)
            }
        }
        return Completion(prompt, text.toString(), seed)
    }

    /** Exposed for tests against the original implementation. */
    internal fun logProbs(input: String): FloatArray = model.withContext { context ->
        context.write(input)
        context.logProbs()
    }

    public companion object {
        /** Longest prompt accepted, as on the page. The model itself only sees the last 128 characters. */
        public const val MAX_PROMPT: Int = 256

        internal fun validateRequest(prompt: String, length: Int, temperature: Double, seed: Long) {
            require(length in 1..1024) { "length must be 1 to 1024" }
            require(temperature.isFinite() && temperature in 0.1..1.6) { "temperature must be 0.1 to 1.6" }
            require(seed in 0..0xFFFFFFFFL) { "seed must be 0 to 4294967295" }
            require(prompt.length <= MAX_PROMPT * 2 && prompt.codePointCount(0, prompt.length) <= MAX_PROMPT) {
                "prompt must be at most $MAX_PROMPT characters"
            }
        }

        /**
         * Loads the Daughter model from [directory] (`vocab.txt` and `weights.f32le`).
         * When [autoDownload] is true (default), missing files are downloaded and SHA-256-verified
         * automatically via [ModelDownloader.ensureDaughter].
         */
        public fun load(directory: Path, autoDownload: Boolean = true): Daughter =
            load(Mode.PAGE, directory, autoDownload)

        /** Load a particular arithmetic mode from a model directory. */
        public fun load(mode: Mode, directory: Path, autoDownload: Boolean = true): Daughter {
            if (autoDownload) ModelDownloader.ensureDaughter(directory)
            val vocab = Files.readString(directory.resolve("vocab.txt"))
            val weights = Files.readAllBytes(directory.resolve("weights.f32le"))
            return create(mode, vocab, weights)
        }

        /**
         * Loads the Daughter model from the default cache directory ([ModelDownloader.defaultDaughterDir]),
         * downloading and SHA-256-verifying it automatically if missing. Falls back to bundled
         * classpath resources (`/daughter/...`) if present.
         */
        public fun load(): Daughter = load(Mode.PAGE)

        /** Choose between the page's operation order and the faster approximate kernels. */
        public fun load(mode: Mode): Daughter {
            val vocabStream = Daughter::class.java.getResourceAsStream("/daughter/vocab.txt")
            val weightsStream = Daughter::class.java.getResourceAsStream("/daughter/weights.f32le")
            if (vocabStream != null && weightsStream != null) {
                val vocab = vocabStream.use { it.readBytes().decodeToString() }
                val weights = weightsStream.use { it.readBytes() }
                return create(mode, vocab, weights)
            }
            vocabStream?.close()
            weightsStream?.close()
            return load(mode, ModelDownloader.defaultDaughterDir(), autoDownload = true)
        }

        private fun create(mode: Mode, vocab: String, raw: ByteArray): Daughter {
            val weights = DaughterWeights(raw)
            return Daughter(when (mode) {
                Mode.PAGE -> PageModel(vocab, weights)
                Mode.FAST -> Model(vocab, weights)
            })
        }
    }
}

/** Generated [text] following [prompt], and the [seed] that reproduces it. */
public data class Completion(val prompt: String, val text: String, val seed: Long) {
    /**
     * Prompt and continuation, cut at the end of a poem. The model sometimes ends a poem after a
     * character or two, so this runs on until there are [MIN_POEM] new characters; the `~` between
     * poems becomes a line break.
     */
    public val poem: String
        get() {
            var end = text.indexOf('~', minOf(MIN_POEM, text.length))
            if (end < 0) end = text.length
            return (prompt.removePrefix("~") + text.take(end)).replace('~', '\n')
                .split('\n').map { it.trim() }.filter { it.isNotEmpty() }.joinToString("\n")
        }

    /** [poem] as lines safe to send in a PRIVMSG; see [daughter.ircLines]. */
    public fun ircLines(maxBytes: Int = 400): List<String> = ircLines(poem, maxBytes)
}

/**
 * Splits [text] into lines safe to send in a PRIVMSG: no line breaks or control characters, none
 * blank, each at most [maxBytes] of UTF-8. Long lines break at a space where there is one.
 */
public fun ircLines(text: String, maxBytes: Int = 400): List<String> {
    require(maxBytes >= 4) { "maxBytes must be at least 4" }
    return text.split('\n', '\r').flatMap { line ->
        val pieces = mutableListOf<String>()
        var rest = line.filterNot { it.isISOControl() }.trim()
        while (rest.isNotEmpty()) {
            var end = 0
            var bytes = 0
            while (end < rest.length) {
                val cp = rest.codePointAt(end)
                bytes += when {
                    cp <= 0x7F -> 1
                    cp <= 0x7FF -> 2
                    cp <= 0xFFFF -> 3
                    else -> 4
                }
                if (bytes > maxBytes) break
                end += Character.charCount(cp)
            }
            if (end < rest.length) rest.lastIndexOf(' ', end).let { if (it > 0) end = it }
            pieces += rest.take(end).trim()
            rest = rest.drop(end).trim()
        }
        pieces
    }
}
