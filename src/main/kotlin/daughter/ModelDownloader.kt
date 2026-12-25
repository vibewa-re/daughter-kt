package daughter

import java.io.ByteArrayOutputStream
import java.io.IOException
import java.io.InputStream
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.nio.charset.StandardCharsets
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.time.Duration
import java.util.Base64
import java.util.zip.GZIPInputStream

/**
 * Downloads and SHA-256-verifies the Daughter poetry model and Mozilla Firefox Translations models.
 *
 * All downloads use pinned HTTPS URLs with redirects disabled, strict stream size caps (to guard
 * against truncated or gzip-bomb responses), mandatory SHA-256 verification, and atomic file moves.
 * If the target files already exist with matching SHA-256 hashes, no network or write I/O occurs
 * (safe inside `read_only` containers).
 */
public object ModelDownloader {
    private const val DAUGHTER_PAGE_URL =
        "https://cdn.openai.com/ctf-cdn/daughter-poetry-sampler/ee89db84-2c67-4b71-8e74-06f09fb077b5/index.html"
    public const val VOCAB_SHA256: String =
        "4af923827e06310b888bb1b931da44d610e246b7ceb101a9c8ab2dd74e2ac792"
    public const val WEIGHTS_SHA256: String =
        "c5eec640fe2d67322d0d941c1519bc04d019a273829678097e3fc5f20a696142"

    private const val MOZILLA_BASE =
        "https://storage.googleapis.com/moz-fx-translations-data--303e-prod-translations-data/models"
    private const val ZH_EN_PATH = "zh_hant-en/zh_hant_openlid_zh_tw_lr0002_WJi5Ozi7SZWC6hgfD5GhTA/exported"
    private const val EN_ZH_PATH = "en-zh_hant/zh_hant_llmaat_finetune10M_qe8_f2_aQ8azdOMQOSBVjBDOVDIZQ/exported"

    private const val MAX_HTML_BYTES = 10L * 1024L * 1024L // 10 MB
    private const val MAX_COMPRESSED_BYTES = 64L * 1024L * 1024L // 64 MB
    private const val MAX_DECOMPRESSED_BYTES = 64L * 1024L * 1024L // 64 MB

    private data class RemoteModelFile(val relativePath: String, val sha256: String, val url: String)

    private val TRANSLATION_FILES: List<RemoteModelFile> = listOf(
        RemoteModelFile(
            "zh-en/model",
            "0aee91790894458f5d367551f6edcd4c9cb97852c34f221bcbf9f4701ebcf0cd",
            "$MOZILLA_BASE/$ZH_EN_PATH/model.zh_hanten.intgemm.alphas.bin.gz",
        ),
        RemoteModelFile(
            "zh-en/lex",
            "aa7daf6cfc85c0cd2c10e2944d66f6da55497c9c6408789f3adfded4074c2fb1",
            "$MOZILLA_BASE/$ZH_EN_PATH/lex.50.50.zh_hanten.s2t.bin.gz",
        ),
        RemoteModelFile(
            "zh-en/srcvocab",
            "5cc6a76611dbf86219f109141533606b15ecb34eee83673bb86b2c16b14734db",
            "$MOZILLA_BASE/$ZH_EN_PATH/srcvocab.zh_hanten.spm.gz",
        ),
        RemoteModelFile(
            "zh-en/trgvocab",
            "7bf002db37c10d3b114cc5588d7fdcb16c57d0fd1e2c34354c22cc9f0b6c3c29",
            "$MOZILLA_BASE/$ZH_EN_PATH/trgvocab.zh_hanten.spm.gz",
        ),
        RemoteModelFile(
            "en-zh/model",
            "559ab90d723a58c1f1e2ab7cc12137bc667af5ba3e325e3eb30b5cdc930db520",
            "$MOZILLA_BASE/$EN_ZH_PATH/model.enzh_hant.intgemm.alphas.bin.gz",
        ),
        RemoteModelFile(
            "en-zh/lex",
            "d891404d1436a7334df12539fe30a26f9e9f2b80bd42fdb8b5f8849e8a1e942b",
            "$MOZILLA_BASE/$EN_ZH_PATH/lex.50.50.enzh_hant.s2t.bin.gz",
        ),
        RemoteModelFile(
            "en-zh/srcvocab",
            "2266df70492162a249ab1c0154f929bd6098b246544c666c1a0d5a24dde7d2ea",
            "$MOZILLA_BASE/$EN_ZH_PATH/srcvocab.enzh_hant.spm.gz",
        ),
        RemoteModelFile(
            "en-zh/trgvocab",
            "22b91a4436d70b91ab8777c677252ab5fae2bc284d71f977df5206c110e3444c",
            "$MOZILLA_BASE/$EN_ZH_PATH/trgvocab.enzh_hant.spm.gz",
        ),
    )

    private val client: HttpClient by lazy {
        HttpClient.newBuilder()
            .followRedirects(HttpClient.Redirect.NEVER)
            .connectTimeout(Duration.ofSeconds(15))
            .build()
    }

    /** Default root directory for cached models (`DAUGHTER_MODEL_DIR`, `XDG_CACHE_HOME/daughter`, or `~/.cache/daughter`). */
    public fun defaultCacheDir(): Path {
        System.getenv("DAUGHTER_MODEL_DIR")?.takeIf { it.isNotBlank() }?.let { return Path.of(it) }
        System.getenv("XDG_CACHE_HOME")?.takeIf { it.isNotBlank() }?.let { return Path.of(it, "daughter") }
        val home = System.getProperty("user.home").orEmpty()
        return if (home.isNotEmpty()) Path.of(home, ".cache", "daughter") else Path.of("models")
    }

    /** Default directory for the Daughter poetry weights (`vocab.txt` and `weights.f32le`). */
    public fun defaultDaughterDir(): Path = defaultCacheDir().resolve("daughter")

    /** Default directory for Mozilla's `zh-en` and `en-zh` translation models. */
    public fun defaultTranslationDir(): Path = defaultCacheDir().resolve("translation")

    /**
     * Ensures `vocab.txt` and `weights.f32le` exist in [directory] with verified SHA-256 hashes,
     * downloading and extracting them from the upstream Daughter page if missing.
     */
    @Synchronized
    public fun ensureDaughter(directory: Path = defaultDaughterDir()): Path {
        val vocabPath = directory.resolve("vocab.txt")
        val weightsPath = directory.resolve("weights.f32le")
        if (verifyFile(vocabPath, VOCAB_SHA256) && verifyFile(weightsPath, WEIGHTS_SHA256)) {
            return directory
        }

        val htmlBytes = downloadBytes(DAUGHTER_PAGE_URL, MAX_HTML_BYTES)
        val html = String(htmlBytes, StandardCharsets.UTF_8)

        val vocabStr = extractJsonPage(html)
        val vocabBytes = vocabStr.toByteArray(StandardCharsets.UTF_8)
        val gotVocabHash = sha256Hex(vocabBytes)
        if (gotVocabHash != VOCAB_SHA256) {
            throw IOException("Daughter vocab.txt SHA-256 mismatch: expected $VOCAB_SHA256, got $gotVocabHash")
        }

        val packedB64 = extractPackedBase64(html)
        val weightsBytes = Base64.getDecoder().decode(packedB64)
        val gotWeightsHash = sha256Hex(weightsBytes)
        if (gotWeightsHash != WEIGHTS_SHA256) {
            throw IOException("Daughter weights.f32le SHA-256 mismatch: expected $WEIGHTS_SHA256, got $gotWeightsHash")
        }

        Files.createDirectories(directory)
        writeAtomically(vocabPath, vocabBytes)
        writeAtomically(weightsPath, weightsBytes)
        return directory
    }

    /**
     * Ensures all Mozilla Firefox Translations `zh-en` and `en-zh` files exist in [directory] with
     * verified SHA-256 hashes, downloading and decompressing any missing files.
     */
    @Synchronized
    public fun ensureTranslation(directory: Path = defaultTranslationDir()): Path {
        for (item in TRANSLATION_FILES) {
            val target = directory.resolve(item.relativePath)
            if (verifyFile(target, item.sha256)) continue
            Files.createDirectories(target.parent)
            downloadGzipVerified(item.url, target, item.sha256)
        }
        return directory
    }

    /** Ensures both the Daughter poetry model and Mozilla translation models are present and verified. */
    public fun ensureAll(
        daughterDir: Path = defaultDaughterDir(),
        translationDir: Path = defaultTranslationDir(),
    ) {
        ensureDaughter(daughterDir)
        ensureTranslation(translationDir)
    }

    internal fun verifyFile(path: Path, expectedSha256: String): Boolean {
        if (!Files.isRegularFile(path)) return false
        val md = MessageDigest.getInstance("SHA-256")
        val buf = ByteArray(65536)
        Files.newInputStream(path).use { input ->
            while (true) {
                val n = input.read(buf)
                if (n < 0) break
                md.update(buf, 0, n)
            }
        }
        return toHex(md.digest()) == expectedSha256
    }

    private fun downloadBytes(url: String, maxBytes: Long): ByteArray {
        val request = HttpRequest.newBuilder(URI.create(url))
            .timeout(Duration.ofSeconds(60))
            .GET()
            .build()
        val response = client.send(request, HttpResponse.BodyHandlers.ofInputStream())
        if (response.statusCode() != 200) {
            response.body().close()
            throw IOException("HTTP ${response.statusCode()} downloading $url")
        }
        response.body().use { input ->
            val out = ByteArrayOutputStream()
            val buf = ByteArray(65536)
            var total = 0L
            while (true) {
                val n = input.read(buf)
                if (n < 0) break
                total += n
                if (total > maxBytes) throw IOException("Download exceeded $maxBytes bytes: $url")
                out.write(buf, 0, n)
            }
            return out.toByteArray()
        }
    }

    private fun downloadGzipVerified(url: String, target: Path, expectedSha256: String) {
        val request = HttpRequest.newBuilder(URI.create(url))
            .timeout(Duration.ofSeconds(120))
            .GET()
            .build()
        val response = client.send(request, HttpResponse.BodyHandlers.ofInputStream())
        if (response.statusCode() != 200) {
            response.body().close()
            throw IOException("HTTP ${response.statusCode()} downloading $url")
        }
        val part = target.resolveSibling("${target.fileName}.part")
        try {
            val md = MessageDigest.getInstance("SHA-256")
            response.body().use { raw ->
                GZIPInputStream(BoundedInputStream(raw, MAX_COMPRESSED_BYTES, url)).use { gz ->
                    Files.newOutputStream(part).use { out ->
                        val buf = ByteArray(65536)
                        var total = 0L
                        while (true) {
                            val n = gz.read(buf)
                            if (n < 0) break
                            total += n
                            if (total > MAX_DECOMPRESSED_BYTES) {
                                throw IOException("Decompressed file exceeded $MAX_DECOMPRESSED_BYTES bytes: $url")
                            }
                            md.update(buf, 0, n)
                            out.write(buf, 0, n)
                        }
                    }
                }
            }
            val got = toHex(md.digest())
            if (got != expectedSha256) {
                throw IOException("SHA-256 mismatch for ${target.fileName}: expected $expectedSha256, got $got")
            }
            moveAtomically(part, target)
        } finally {
            Files.deleteIfExists(part)
        }
    }

    private fun writeAtomically(target: Path, bytes: ByteArray) {
        val part = target.resolveSibling("${target.fileName}.part")
        try {
            Files.write(part, bytes)
            moveAtomically(part, target)
        } finally {
            Files.deleteIfExists(part)
        }
    }

    private fun moveAtomically(src: Path, dst: Path) {
        try {
            Files.move(src, dst, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
        } catch (_: Exception) {
            Files.move(src, dst, StandardCopyOption.REPLACE_EXISTING)
        }
    }

    /** Extracts and unescapes the JSON string value of `"page":"..."` from `const meta = {...}`. */
    internal fun extractJsonPage(html: String): String {
        val anchor = html.indexOf("const meta = {")
        if (anchor < 0) throw IOException("Could not find Daughter metadata in upstream page")
        val keyIdx = html.indexOf("\"page\":\"", anchor)
        if (keyIdx < 0) throw IOException("Could not find Daughter vocabulary in upstream page")
        var i = keyIdx + "\"page\":\"".length
        val sb = StringBuilder(384)
        while (i < html.length) {
            val ch = html[i++]
            when (ch) {
                '"' -> return sb.toString()
                '\\' -> {
                    if (i >= html.length) throw IOException("Truncated escape in Daughter vocabulary")
                    when (val esc = html[i++]) {
                        '"', '\\', '/' -> sb.append(esc)
                        'n' -> sb.append('\n')
                        'r' -> sb.append('\r')
                        't' -> sb.append('\t')
                        'b' -> sb.append('\b')
                        'f' -> sb.append('\u000C')
                        'u' -> {
                            if (i + 4 > html.length) throw IOException("Truncated unicode escape")
                            val code = html.substring(i, i + 4).toInt(16)
                            sb.append(code.toChar())
                            i += 4
                        }
                        else -> throw IOException("Unexpected escape \\$esc in Daughter vocabulary")
                    }
                }
                else -> sb.append(ch)
            }
        }
        throw IOException("Unterminated Daughter vocabulary string")
    }

    /** Extracts the Base64 payload from `const packed = '...'`. */
    internal fun extractPackedBase64(html: String): String {
        val prefix = "const packed = '"
        val start = html.indexOf(prefix)
        if (start < 0) throw IOException("Could not find Daughter packed weights in upstream page")
        val from = start + prefix.length
        val end = html.indexOf('\'', from)
        if (end < 0) throw IOException("Unterminated Daughter packed weights string")
        return html.substring(from, end)
    }

    private fun sha256Hex(bytes: ByteArray): String =
        toHex(MessageDigest.getInstance("SHA-256").digest(bytes))

    private fun toHex(bytes: ByteArray): String = buildString(bytes.size * 2) {
        val hex = "0123456789abcdef"
        for (b in bytes) {
            val v = b.toInt() and 0xFF
            append(hex[v ushr 4])
            append(hex[v and 0x0F])
        }
    }

    private class BoundedInputStream(
        private val delegate: InputStream,
        private val limit: Long,
        private val label: String,
    ) : InputStream() {
        private var readSoFar = 0L

        override fun read(): Int {
            val b = delegate.read()
            if (b >= 0 && ++readSoFar > limit) throw IOException("Download exceeded $limit bytes: $label")
            return b
        }

        override fun read(b: ByteArray, off: Int, len: Int): Int {
            val n = delegate.read(b, off, len)
            if (n > 0) {
                readSoFar += n
                if (readSoFar > limit) throw IOException("Download exceeded $limit bytes: $label")
            }
            return n
        }

        override fun close() = delegate.close()
    }
}

/** CLI entry point for pre-downloading models (e.g., during Docker image builds): `<daughterDir> <translationDir>`. */
public fun downloadModelsMain(args: Array<String>) {
    val daughterDir = if (args.isNotEmpty()) Path.of(args[0]) else ModelDownloader.defaultDaughterDir()
    val translationDir = if (args.size > 1) Path.of(args[1]) else ModelDownloader.defaultTranslationDir()
    ModelDownloader.ensureAll(daughterDir, translationDir)
}
