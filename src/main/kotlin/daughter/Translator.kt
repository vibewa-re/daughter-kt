package daughter

import java.nio.file.Path

/**
 * Local English/Traditional Chinese translation using Mozilla's Firefox Translations models
 * running natively in pure Kotlin (no Node.js or WebAssembly subprocess).
 *
 * Models load on the first call, or eagerly with [start]. Safe to call concurrently from several
 * threads. When [autoDownload] is true (default), missing model files are downloaded and verified
 * against their pinned SHA-256 hashes via [ModelDownloader.ensureTranslation].
 */
public class Translator(
    directory: Path = ModelDownloader.defaultTranslationDir(),
    private val autoDownload: Boolean = true,
) : AutoCloseable {
    private val directory: Path = directory.toAbsolutePath().normalize()
    @Volatile private var closed = false
    @Volatile private var models: Pair<MarianModel, MarianModel>? = null // (zhEn, enZh)
    private val loadLock = Any()

    /** Loads both translation models now, so the first translation is not slower than the rest. */
    public fun start() {
        ensureLoaded()
    }

    /** Translates Traditional Chinese to English, preserving `~` poem breaks and line breaks. */
    public fun toEnglish(chinese: String): String {
        require(chinese.length <= MAX_TEXT) { "text must be at most $MAX_TEXT characters" }
        val (zhEn, _) = ensureLoaded()
        if (chinese.isBlank()) return ""

        // Match the Daughter page: keep poem & line breaks, translate each repeated Han sentence once.
        val units = LinkedHashMap<String, Int>()
        val tokens = mutableListOf<Any>() // String (separator) or List<String> (sentences)
        var last = 0
        for (match in SEP_REGEX.findAll(chinese)) {
            if (match.range.first > last) {
                tokens.add(splitChinesePiece(chinese.substring(last, match.range.first), units))
            }
            tokens.add(match.value)
            last = match.range.last + 1
        }
        if (last < chinese.length) {
            tokens.add(splitChinesePiece(chinese.substring(last), units))
        }

        val unitList = units.keys.toList()
        val rawTranslated = zhEn.translateSentences(unitList)
        val translated = Array(rawTranslated.size) { i -> rawTranslated[i].ifEmpty { "…" } }

        val joined = StringBuilder()
        for (part in tokens) {
            if (part is String) {
                joined.append(part)
            } else {
                @Suppress("UNCHECKED_CAST")
                val list = part as List<String>
                for (i in list.indices) {
                    if (i > 0) joined.append(' ')
                    val s = list[i]
                    val idx = units[s]
                    joined.append(if (idx != null) translated[idx] else s)
                }
            }
        }
        return joined.toString()
            .replace("~", " ~ ")
            .replace(SPACE_AROUND_NL, "\n")
            .trim()
    }

    /** Translates English to Traditional Chinese, with the full-width punctuation Daughter knows. */
    public fun toChinese(english: String): String {
        require(english.length <= MAX_TEXT) { "text must be at most $MAX_TEXT characters" }
        val (_, enZh) = ensureLoaded()
        if (english.isBlank()) return ""

        val lines = english.split('\n').map { it.trim() }
        // Keep this index local to one request, just like the Chinese sentence index.
        val units = LinkedHashMap<String, Int>()
        for (line in lines) if (line.isNotEmpty()) units.putIfAbsent(line, units.size)
        val translatedLines = enZh.translateSentences(units.keys.toList())
        val result = lines.joinToString("\n") { line ->
            if (line.isEmpty()) "" else translatedLines[units.getValue(line)]
        }.trim()
        return buildString(result.length) {
            for (ch in result) append(FULL_WIDTH[ch] ?: ch)
        }
    }

    override fun close() {
        synchronized(loadLock) {
            closed = true
            models = null
        }
    }

    private fun ensureLoaded(): Pair<MarianModel, MarianModel> {
        check(!closed) { "Translator is closed" }
        models?.let { return it }
        synchronized(loadLock) {
            check(!closed) { "Translator is closed" }
            models?.let { return it }
            if (autoDownload) ModelDownloader.ensureTranslation(directory)
            val pair = MarianModel.load(directory.resolve("zh-en")) to MarianModel.load(directory.resolve("en-zh"))
            models = pair
            return pair
        }
    }

    private fun splitChinesePiece(piece: String, units: LinkedHashMap<String, Int>): List<String> {
        val trimmed = piece.trim()
        if (trimmed.isEmpty()) return emptyList()
        val lines = SENTENCE_REGEX.findAll(trimmed).map { it.value.trim() }.filter { it.isNotEmpty() }.toList()
        for (s in lines) {
            if (hasHan(s) && s !in units) units[s] = units.size
        }
        return lines
    }

    private fun hasHan(s: String): Boolean {
        var i = 0
        while (i < s.length) {
            val cp = s.codePointAt(i)
            if (Character.UnicodeScript.of(cp) == Character.UnicodeScript.HAN) return true
            i += Character.charCount(cp)
        }
        return false
    }

    public companion object {
        /** Longest text accepted by one call. */
        public const val MAX_TEXT: Int = 4000
        private val FULL_WIDTH = mapOf(',' to '，', '.' to '。', '?' to '？', '!' to '！', ':' to '：')
        private val SEP_REGEX = Regex("[~\\n]+")
        private val SENTENCE_REGEX = Regex("[^。！？]*[。！？]+|[^。！？]+$")
        private val SPACE_AROUND_NL = Regex(" *\\n *")
    }
}
