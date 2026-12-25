package daughter

import java.util.concurrent.Callable
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class DaughterTest {
    private class Reference(line: String) {
        private val fields = line.split('\t').map { it.replace("\\n", "\n").replace("\\\\", "\\") }
        val input = fields[0]
        val temperature = fields[1].toDouble()
        val seed = fields[2].toLong()
        val length = fields[3].toInt()
        val text = fields[4]
        val logProbs = fields[5].split(',').map { it.toDouble() }
    }

    // Recorded by running the page's own JavaScript.
    private val references = javaClass.getResource("/reference.tsv")!!.readText().trimEnd('\n').split('\n').map(::Reference)

    private fun run(r: Reference) =
        daughter.generate(r.input, r.length, r.temperature, r.seed, newPoem = false).text

    @Test fun `log probabilities match the page`() {
        assertEquals(6, references.size)
        for (r in references) {
            val worst = daughter.logProbs(r.input).zip(r.logProbs) { a, b -> abs(a - b) }.max()
            println("worst log-prob difference: $worst")
            assertTrue(worst < 1e-5, "${r.input}: $worst")
        }
    }

    @Test fun `seeded samples match the page`() {
        for (r in references) assertEquals(r.text, run(r))
    }

    @Test fun `one instance serves several threads`() {
        val pool = Executors.newFixedThreadPool(4)
        try {
            val results = pool.invokeAll(List(12) { i -> Callable { run(references[i % 6]) } })
            results.forEachIndexed { i, result -> assertEquals(references[i % 6].text, result.get()) }
        } finally {
            pool.shutdownNow()
        }
    }

    @Test fun `prompt handling`() {
        assertEquals(daughter.generate("", seed = 5).text, daughter.generate("~", seed = 5, newPoem = false).text)
        assertEquals(setOf("h", "😀"), daughter.unknownCharacters("我h愛😀h"))
        assertFailsWith<IllegalArgumentException> { daughter.generate("我".repeat(257)) }
        assertFailsWith<IllegalArgumentException> { daughter.generate("😀".repeat(257)) }
        assertFailsWith<IllegalArgumentException> { daughter.generate(temperature = 0.0) }
        assertFailsWith<IllegalArgumentException> { daughter.generate(temperature = Double.NaN) }
        assertFailsWith<IllegalArgumentException> { daughter.generate(temperature = Double.POSITIVE_INFINITY) }
        assertFailsWith<IllegalArgumentException> { daughter.generate(length = 0) }
        assertFailsWith<IllegalArgumentException> { daughter.generate(length = 1025) }
        assertFailsWith<IllegalArgumentException> { daughter.generate(seed = -1L) }
        assertFailsWith<IllegalArgumentException> { daughter.generate(seed = 0x1_0000_0000L) }
    }

    @Test fun `adversarial inputs and rollover boundaries`() {
        // 256 supplementary-plane emojis (512 UTF-16 code units, 256 code points)
        val emojis = "😀".repeat(256)
        assertEquals(80, daughter.generate(emojis, length = 80, seed = 7).text.length)

        // Lone surrogates, NUL, CTCP, CRLF control chars never crash or emit UNKNOWN ('＊')
        val hostile = "\u0000\u0001ACTION\r\nPRIVMSG #x :hi\uD800\uDC00\uD800"
        val completion = daughter.generate(hostile, length = 80, temperature = 0.1, seed = 9)
        assertEquals(80, completion.text.length)
        assertTrue('＊' !in completion.text)
        assertTrue(completion.ircLines().all { line -> line.none { it.isISOControl() } })

        // Rollover boundary prompt lengths and generation lengths are deterministic
        for (promptLen in listOf(1, 3, 4, 64, 127, 128, 129, 192, 255, 256)) {
            val p = "月".repeat(promptLen)
            val a = daughter.generate(p, length = 16, seed = 42).text
            val b = daughter.generate(p, length = 16, seed = 42).text
            assertEquals(a, b)
            assertEquals(16, a.length)
        }
        assertEquals(1024, daughter.generate("今夜的月", length = 1024, seed = 123).text.length)
    }

    @Test fun `concurrent pooled contexts stay isolated`() {
        val pool = Executors.newFixedThreadPool(8)
        try {
            val expected = references.map { run(it) }
            val results = pool.invokeAll(List(64) { i -> Callable { run(references[i % 6]) } })
            results.forEachIndexed { i, result -> assertEquals(expected[i % 6], result.get()) }
        } finally {
            pool.shutdownNow()
        }
    }

    @Test fun `poem ends at the first break after enough text`() {
        val long = "花".repeat(16)
        assertEquals("月$long", Completion("~月", "$long~別的", 1).poem)
        assertEquals("月，\n$long", Completion("月", "，~$long~別的", 1).poem)
        assertEquals("月", Completion("月", "~", 1).poem)
    }

    @Test fun `irc lines are safe to send`() {
        assertEquals(listOf("月兒來", "花"), Completion("月", "兒來\n花", 1).ircLines())
        assertEquals(listOf("新詩"), Completion("", "~新詩~", 1).ircLines())
        assertEquals(listOf("a", "QUIT"), Completion("a\r\nQUIT\u0000", "~", 1).ircLines())
        assertEquals(listOf("月月", "月月", "月"), Completion("", "月".repeat(5), 1).ircLines(maxBytes = 7))
        assertEquals(listOf("one two", "three"), ircLines("one two three", maxBytes = 9))
        assertEquals(listOf("one two", "three"), ircLines("one two three", maxBytes = 7))
    }

    private companion object {
        val daughter = Daughter.load()
    }
}
