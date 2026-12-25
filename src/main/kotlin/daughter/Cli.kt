package daughter

import java.nio.file.Files
import java.nio.file.Path

private const val HELP = """Type an opening line in English or Chinese; press Enter alone for a surprise.
  /temp 0.85   randomness, 0.1 to 1.6
  /length 80   new characters, 1 to 1024
  /seed 42     repeat a poem (/seed alone goes back to random)
  /quit"""

/**
 * Terminal chat for trying the library; see the `daughter` script.
 * Pass `--download [daughterDir] [translationDir]` to pre-fetch models, or pass a prompt directly.
 */
public fun main(args: Array<String>) {
    if (args.isNotEmpty() && args[0] == "--download") {
        downloadModelsMain(args.drop(1).toTypedArray())
        return
    }

    val translationDir = System.getenv("TRANSLATION_DIR")?.takeIf { it.isNotBlank() }?.let(Path::of)
        ?: Path.of("translation").takeIf { Files.isRegularFile(it.resolve("zh-en/model")) }
        ?: ModelDownloader.defaultTranslationDir()

    Translator(translationDir).use { translator ->
        val daughter = BilingualDaughter(Daughter.load(), translator)
        var temperature = 0.85
        var length = 80
        var seed: Long? = null

        fun write(prompt: String) {
            val poem = daughter.generate(prompt, length, temperature, seed ?: (0..0xFFFFFFFFL).random())
            poem.chineseLines().forEach { println("  $it") }
            println()
            poem.englishLines().forEach { println("  $it") }
            val unknown = if (poem.unknown.isEmpty()) "" else ", could not read: ${poem.unknown.joinToString(" ")}"
            println("  [seed ${poem.seed}$unknown]\n")
        }

        if (args.isNotEmpty()) return write(args.joinToString(" "))

        println("Loading...")
        translator.start()
        println("$HELP\n")
        val input = System.`in`.bufferedReader()
        while (true) {
            print("daughter> ")
            System.out.flush()
            val line = input.readLine()?.trim() ?: break
            val value = line.substringAfter(' ', "").trim()
            try {
                when (line.substringBefore(' ')) {
                    "/quit", "/exit" -> break
                    "/temp" -> temperature = value.toDouble().also { require(it in 0.1..1.6) { "0.1 to 1.6, please" } }
                    "/length" -> length = value.toInt().also { require(it in 1..1024) { "1 to 1024, please" } }
                    "/seed" -> seed = if (value.isEmpty()) null else
                        value.toLong().also { require(it in 0..0xFFFFFFFFL) { "0 to 4294967295, please" } }
                    else -> if (line.startsWith("/")) println(HELP) else write(line)
                }
            } catch (e: NumberFormatException) {
                println("  That is not a number I can use.")
            } catch (e: Exception) {
                println("  ${e.message}")
            }
        }
    }
}
