package daughter

import java.util.concurrent.ThreadLocalRandom

/**
 * [Daughter] for English speakers: translates the opening line in, and the poem back out.
 *
 * ```
 * val translator = Translator()
 * val daughter = BilingualDaughter(Daughter.load(), translator)
 * daughter.generate("the moon tonight").englishLines().forEach { bot.say(channel, it) }
 * ```
 */
public class BilingualDaughter(private val daughter: Daughter, private val translator: Translator) {
    /**
     * Writes a poem from [prompt], which may be English, Chinese or blank. Text that already has
     * Chinese characters in it is used as it is. For the other settings see [Daughter.generate].
     */
    public fun generate(
        prompt: String = "",
        length: Int = 80,
        temperature: Double = 0.85,
        seed: Long = ThreadLocalRandom.current().nextLong(1L shl 32),
    ): BilingualPoem = generate(prompt, length, temperature, seed, newPoem = true, full = false, translateOutput = true)

    /**
     * Writes a poem with full control over generation and translation options.
     *
     * @param newPoem put `~` before the opening so the model treats it as the start of a new poem.
     * @param full return all [length] generated characters instead of cutting at the first poem break.
     * @param translateOutput translate the generated Chinese poem into English; set false for Chinese-only output.
     */
    public fun generate(
        prompt: String = "",
        length: Int = 80,
        temperature: Double = 0.85,
        seed: Long = ThreadLocalRandom.current().nextLong(1L shl 32),
        newPoem: Boolean = true,
        full: Boolean = false,
        translateOutput: Boolean = true,
    ): BilingualPoem {
        require(prompt.codePointCount(0, prompt.length) <= MAX_PROMPT && prompt.length <= MAX_PROMPT * 2) {
            "prompt must be at most $MAX_PROMPT characters"
        }
        val opening = opening(prompt.replace('~', ' ').trim())
        val completion = daughter.generate(opening, length, temperature, seed, newPoem = newPoem)
        val chinese = if (full) {
            (opening.removePrefix("~") + completion.text).replace('~', '\n')
                .split('\n').map { it.trim() }.filter { it.isNotEmpty() }.joinToString("\n")
        } else {
            completion.poem
        }
        val english = if (translateOutput) translator.toEnglish(chinese) else ""
        return BilingualPoem(opening, chinese, english, seed, daughter.unknownCharacters(opening))
    }

    private fun opening(prompt: String): String {
        val isChinese = prompt.codePoints().anyMatch { Character.UnicodeScript.of(it) == Character.UnicodeScript.HAN }
        if (prompt.isEmpty() || isChinese) return prompt
        val chinese = translator.toChinese(prompt).replace('~', ' ').trim()
        // The translator may add a full stop, which would end the line the poem should continue.
        val unfinished = if (prompt.last() in ".?!") chinese else chinese.trimEnd('。')
        return unfinished.codePoints().limit(Daughter.MAX_PROMPT.toLong()).toArray()
            .joinToString("") { String(Character.toChars(it)) }
    }

    public companion object {
        /** Longest prompt accepted, in any language. */
        public const val MAX_PROMPT: Int = 256
    }
}

/**
 * A poem in both languages.
 *
 * @property opening the opening line the model was given, in Chinese.
 * @property chinese the whole poem, starting with [opening].
 * @property english machine translation of [chinese], or blank when output translation was skipped.
 * @property unknown characters of [opening] outside Daughter's vocabulary, which it could not read.
 */
public data class BilingualPoem(
    val opening: String,
    val chinese: String,
    val english: String,
    val seed: Long,
    val unknown: Set<String>,
) {
    /** [chinese] as lines safe to send in a PRIVMSG; see [ircLines]. */
    public fun chineseLines(maxBytes: Int = 400): List<String> = ircLines(chinese, maxBytes)

    /** [english] as lines safe to send in a PRIVMSG; see [ircLines]. */
    public fun englishLines(maxBytes: Int = 400): List<String> = ircLines(english, maxBytes)
}
