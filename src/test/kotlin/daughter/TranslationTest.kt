package daughter

import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.Callable
import java.util.concurrent.Executors
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class TranslationTest {
    private val translationDir = Path.of("translation").takeIf { Files.isRegularFile(it.resolve("zh-en/model")) }
        ?: ModelDownloader.defaultTranslationDir()
    private val translator = Translator(translationDir)

    @AfterTest fun close() = translator.close()

    @Test fun `translates both ways natively without spawning child processes`() {
        val childrenBefore = ProcessHandle.current().children().count()
        assertEquals("我愛你", translator.toChinese("I love you"))
        assertEquals("你還記得嗎？", translator.toChinese("Do you still remember?"))
        assertEquals("今晚的月亮", translator.toChinese("the moon tonight"))
        assertEquals("我的老貓", translator.toChinese("my old cat"))

        println("SAMPLE 今夜的月 => ${translator.toEnglish("今夜的月")}")
        assertTrue("love" in translator.toEnglish("我愛你").lowercase())
        assertEquals("", translator.toEnglish(" "))
        assertEquals("", translator.toChinese("   "))
        assertEquals(childrenBefore, ProcessHandle.current().children().count())

        assertFailsWith<IllegalArgumentException> { translator.toChinese("a".repeat(Translator.MAX_TEXT + 1)) }
        assertFailsWith<IllegalArgumentException> { translator.toEnglish("月".repeat(Translator.MAX_TEXT + 1)) }

        translator.close()
        assertFailsWith<IllegalStateException> { translator.toChinese("I love you") }
        assertFailsWith<IllegalStateException> { translator.toEnglish("我愛你") }
    }

    @Test fun `native translator handles adversarial input and concurrency`() {
        translator.start()
        // Long unpunctuated input triggers max-length-break chunking without crashing
        val longInput = "moon ".repeat(200)
        assertTrue(translator.toChinese(longInput).isNotEmpty())
        // Emojis & control characters exercise SentencePiece UTF-8 byte fallback safely
        assertTrue(translator.toEnglish("月😀\u0000\u0001花").isNotEmpty())

        val pool = Executors.newFixedThreadPool(4)
        try {
            val tasks = List(12) { i ->
                Callable {
                    if (i % 2 == 0) translator.toChinese("I love you")
                    else translator.toEnglish("我愛你")
                }
            }
            val results = pool.invokeAll(tasks).map { it.get() }
            results.forEachIndexed { i, out ->
                if (i % 2 == 0) assertEquals("我愛你", out)
                else assertTrue("love" in out.lowercase())
            }
        } finally {
            pool.shutdownNow()
        }
    }

    @Test fun `writes bilingual poems`() {
        val daughter = BilingualDaughter(Daughter.load(), translator)
        for ((i, prompt) in listOf("the moon tonight", "I love you", "my old cat", "春風又來", "").withIndex()) {
            val poem = daughter.generate(prompt, seed = i + 1L)
            println("SAMPLE $prompt => $poem")
            assertTrue(poem.chinese.startsWith(poem.opening))
            assertTrue(poem.englishLines().isNotEmpty() && poem.chineseLines().isNotEmpty())
            assertEquals(poem, daughter.generate(prompt, seed = i + 1L))
        }
        assertEquals("春風又來", daughter.generate("春風又來").opening)
        assertEquals("我愛你", daughter.generate("I love you").opening)
        assertFailsWith<IllegalArgumentException> { daughter.generate("a".repeat(257)) }
    }

    @Test fun `batched sentence translation matches single-sentence decoding exactly`() {
        ModelDownloader.ensureTranslation(translationDir)
        val model = MarianModel.load(translationDir.resolve("zh-en"))
        val sentences = listOf(
            "你好嗎？",
            "我聽你唱我呀。",
            "愛你呀。",
            "我說，我的君名字。",
            "我說我的第一年。",
            "一點。",
            "春已來。",
            "我還想你。",
            "我記得你的名",
            "今生一年。",
        )
        val expected = sentences.map { model.translateSentence(it) }
        val actual = model.translateSentences(sentences).toList()
        assertEquals(expected, actual)
    }

    @Test fun `repeated English lines retain order spacing and punctuation`() {
        val lines = "my old cat\n\n the moon tonight \n my old cat \nDo you still remember?\nthe moon tonight"
        assertEquals("我的老貓\n\n今晚的月亮\n我的老貓\n你還記得嗎？\n今晚的月亮", translator.toChinese(lines))
        val repeated = "my old cat\n".repeat(300)
        assertEquals("我的老貓\n".repeat(300).trimEnd(), translator.toChinese(repeated))
        assertEquals("我愛你", translator.toChinese("I love you"))
    }

    @Test fun `multi-batch candidate masks and long chunks match independent decoding`() {
        ModelDownloader.ensureTranslation(translationDir)
        val model = MarianModel.load(translationDir.resolve("en-zh"))
        val short = listOf("I", "my old cat", "I love you", "Do you still remember?", "the moon tonight", "", "sky")
        val long = "moon ".repeat(128)
        val sentences = List(35) { short[it % short.size] } + long
        val independent = sentences.distinct().associateWith(model::translateSentence)
        assertEquals(sentences.map(independent::getValue), model.translateSentences(sentences).toList())
        assertEquals("我愛你", model.translateSentence("I love you"))
    }

    @Test fun `sparse projection preserves active column order for every token`() {
        val cols = 13
        val rows = 9
        val weights = Array(cols) { c -> ByteArray(rows) { r -> (17 * c - 11 * r).toByte() } }
        val hidden = Array(7) { b -> FloatArray(cols) { c ->
            when (b) {
                0 -> 0f
                1 -> (c + 1).toFloat()
                else -> ((c * b) % 9 - 5) * 0.125f
            }
        } }
        val bias = FloatArray(rows) { it * 0.13f }
        val scale = 0.17f
        val expected = Array(hidden.size) { b ->
            FloatArray(rows) { r ->
                var sum = bias[r]
                for (c in 0 until cols) if (hidden[b][c] > 0f) {
                    val v = hidden[b][c] * scale
                    val w = weights[c][r].toFloat()
                    sum = if (HARDWARE_FMA) Math.fma(v, w, sum) else sum + v * w
                }
                sum
            }
        }
        // Identical source IDs can still have different activations due to position and context.
        for (ids in listOf(null, intArrayOf(42, 42, 42, 42, 5, 6, 7))) {
            val actual = Array(hidden.size) { FloatArray(rows) { Float.NaN } }
            val scratch = Array(hidden.size) { hidden[it].copyOf() }
            marianBatchSparseReluI8(
                weights, bias, scratch, scale, actual, hidden.size, cols, rows, IntArray(cols), FloatArray(cols), ids,
            )
            for (b in hidden.indices) assertContentEquals(expected[b], actual[b])
        }
    }

    @Test fun `auto downloader fetches and SHA-256-verifies Daughter weights`() {
        val tmp = Files.createTempDirectory("daughter-dl-test")
        try {
            ModelDownloader.ensureDaughter(tmp)
            assertTrue(ModelDownloader.verifyFile(tmp.resolve("vocab.txt"), ModelDownloader.VOCAB_SHA256))
            assertTrue(ModelDownloader.verifyFile(tmp.resolve("weights.f32le"), ModelDownloader.WEIGHTS_SHA256))
            val d = Daughter.load(tmp, autoDownload = false)
            assertEquals(80, d.generate("今夜的月", seed = 1).text.length)
        } finally {
            Files.walk(tmp).sorted(Comparator.reverseOrder()).forEach(Files::deleteIfExists)
        }
    }
}
