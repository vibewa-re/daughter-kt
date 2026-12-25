package daughter

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.atomic.AtomicInteger

internal const val VOCAB = 384
internal const val WIDTH = 128
internal const val HALF = WIDTH / 2
internal const val PERIOD = 128
internal const val HEADS = 2
internal const val UNKNOWN = 1

/**
 * Detects whether the current CPU and JVM intrinsify `Math.fma` in hardware.
 * On CPUs/VMs without hardware FMA (such as older Xeons or `kvm64` virtual CPUs),
 * `Math.fma` falls back to pure-software `BigDecimal` emulation (~1000x slower).
 */
internal val HARDWARE_FMA: Boolean = detectHardwareFma()

private fun probeFmaLoop(a: Float, b: Float, c: Float): Float {
    var acc = c
    for (i in 0 until 2048) acc = Math.fma(a, b, acc)
    return acc
}

private fun probeMulAddLoop(a: Float, b: Float, c: Float): Float {
    var acc = c
    for (i in 0 until 2048) acc += a * b
    return acc
}

private fun detectHardwareFma(): Boolean {
    var sink = 0f
    for (w in 0 until 8) {
        sink += probeMulAddLoop(1.0001f, 0.9999f, sink * 1e-6f)
        sink += probeFmaLoop(1.0001f, 0.9999f, sink * 1e-6f)
    }
    val t0 = System.nanoTime()
    for (i in 0 until 4) sink += probeMulAddLoop(1.0001f, 0.9999f, sink * 1e-6f)
    val mulAddNs = System.nanoTime() - t0

    val t1 = System.nanoTime()
    for (i in 0 until 4) sink += probeFmaLoop(1.0001f, 0.9999f, sink * 1e-6f)
    val fmaNs = System.nanoTime() - t1

    if (sink.isNaN()) return false
    return fmaNs < maxOf(mulAddNs * 8L, 1_500_000L)
}

/** The two arithmetic implementations share vocabulary handling and the bounded, wiped pool. */
internal abstract class DaughterEngine(vocabulary: String) {
    interface Session {
        fun write(text: String)
        fun write(word: Int)
        fun sampleNext(temperature: Double, draw01: Double): Int
        fun logProbs(): FloatArray
        fun clear()
    }

    val characters: List<String> = vocabulary.codePoints().toArray().map { String(Character.toChars(it)) }
    val allBmp: Boolean
    val charTable: CharArray

    private val bmpIds = ShortArray(65536) { UNKNOWN.toShort() }
    private val extraIds: Map<Int, Int>

    private val maxPooled = Runtime.getRuntime().availableProcessors().coerceIn(2, 8)
    private val pooledCount = AtomicInteger(0)
    private val pool = ConcurrentLinkedQueue<Session>()

    init {
        val codePoints = vocabulary.codePoints().toArray()
        val seen = HashSet<Int>(VOCAB * 2)
        val extras = HashMap<Int, Int>()
        var bmpOnly = true
        charTable = CharArray(VOCAB)
        require(codePoints.size == VOCAB) { "Unexpected vocabulary size" }
        for (i in 0 until VOCAB) {
            val cp = codePoints[i]
            require(seen.add(cp)) { "Unexpected vocabulary size" }
            if (cp in 0..0xFFFF) {
                bmpIds[cp] = i.toShort()
                charTable[i] = cp.toChar()
            } else {
                bmpOnly = false
                extras[cp] = i
            }
        }
        allBmp = bmpOnly
        extraIds = extras
    }

    fun knows(codePoint: Int): Boolean =
        if (codePoint in 0..0xFFFF) {
            bmpIds[codePoint].toInt() != UNKNOWN || codePoint == charTable[UNKNOWN].code
        } else {
            codePoint in extraIds
        }

    fun tokenId(codePoint: Int): Int =
        if (codePoint in 0..0xFFFF) bmpIds[codePoint].toInt() else (extraIds[codePoint] ?: UNKNOWN)

    protected abstract fun context(): Session

    /** Borrows a reusable [Session] from a bounded pool, wiping mutable state on return. */
    inline fun <T> withContext(block: (Session) -> T): T {
        val ctx = borrowContext()
        try {
            return block(ctx)
        } finally {
            returnContext(ctx)
        }
    }

    @PublishedApi
    internal fun borrowContext(): Session =
        pool.poll()?.also { pooledCount.decrementAndGet() } ?: context()

    @PublishedApi
    internal fun returnContext(ctx: Session) {
        ctx.clear()
        if (pooledCount.incrementAndGet() <= maxPooled) {
            pool.offer(ctx)
        } else {
            pooledCount.decrementAndGet()
        }
    }
}

/** Temporary views of the weight manifest. Engines retain only the tables they need. */
internal class DaughterWeights(weights: ByteArray) {
    val bias2D: Array<FloatArray>
    val pos0Rev: FloatArray? // [128] reversed Toeplitz diagonal (512 B) when Toeplitz
    val pos1Rev: FloatArray?
    val ptrPosRev: FloatArray?
    val pos0: Array<FloatArray>? // [128][128] fallback for non-Toeplitz weights
    val pos1: Array<FloatArray>?
    val ptrPos: Array<FloatArray>?

    val inputD: Array<DoubleArray>
    val outputD: Array<DoubleArray>
    val layers: Array<Layer>
    val pointerQ: FloatArray
    val pointerK: FloatArray

    class Head(square: () -> FloatArray) {
        val q = square()
        val k = square()
        val v = square()
        val o = square()
    }

    class Layer(square: () -> FloatArray) {
        val first = square()
        val second = square()
        val heads = Array(HEADS) { Head(square) }
    }

    init {
        val floats = ByteBuffer.wrap(weights).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        fun take(columns: Int) = FloatArray(WIDTH * columns).also { floats.get(it) }
        fun square() = take(WIDTH)

        // Order matches the weight manifest in the page.
        val descriptors = vocabColumns(take(VOCAB))
        val biasFlat = take(VOCAB)
        // Deduplicate identical bias rows (in the OpenAI Daughter weights all 128 rows are
        // bit-for-bit identical, shrinking 192 KB -> 1.5 KB L1-resident with zero hot-path branches).
        val biasRow0 = FloatArray(VOCAB) { v -> biasFlat[v] }
        var uniformBias = true
        outer@ for (pos in 1 until PERIOD) {
            val off = pos * VOCAB
            for (v in 0 until VOCAB) {
                if (biasFlat[off + v] != biasRow0[v]) {
                    uniformBias = false
                    break@outer
                }
            }
        }
        bias2D = if (uniformBias) {
            Array(PERIOD) { biasRow0 }
        } else {
            Array(PERIOD) { pos -> FloatArray(VOCAB) { v -> biasFlat[pos * VOCAB + v] } }
        }

        // Compress lower-triangular Toeplitz position matrices (192 KB -> 1.5 KB L1-resident),
        // keeping a general 2D fallback if custom weights are ever non-Toeplitz.
        fun loadPosition(): Pair<FloatArray?, Array<FloatArray>?> {
            val flat = square()
            val lastRowOff = (PERIOD - 1) * PERIOD
            val rev = FloatArray(PERIOD) { col -> flat[lastRowOff + col] }
            var toeplitz = true
            check@ for (row in 0 until PERIOD - 1) {
                val rOff = row * PERIOD
                val base = (PERIOD - 1) - row
                for (col in 0..row) {
                    if (flat[rOff + col] != rev[base + col]) {
                        toeplitz = false
                        break@check
                    }
                }
            }
            return if (toeplitz) {
                rev to null
            } else {
                null to Array(PERIOD) { row -> FloatArray(PERIOD) { col -> flat[row * PERIOD + col] } }
            }
        }
        val (p0r, p0m) = loadPosition()
        val (p1r, p1m) = loadPosition()
        val (ppr, ppm) = loadPosition()
        pos0Rev = p0r
        pos0 = p0m
        pos1Rev = p1r
        pos1 = p1m
        ptrPosRev = ppr
        ptrPos = ppm

        inputD = embedding(take(VOCAB), square(), descriptors)
        outputD = embedding(take(VOCAB), square(), descriptors)
        layers = Array(2) { Layer(::square) }
        pointerQ = square()
        pointerK = square()
        require(!floats.hasRemaining()) { "Unexpected weights size" }
    }
}

internal fun transposeSquare(rowMajor: FloatArray): Array<FloatArray> =
    Array(WIDTH) { c -> FloatArray(WIDTH) { r -> rowMajor[r * WIDTH + c] } }

private fun vocabColumns(table: FloatArray): Array<DoubleArray> =
    Array(VOCAB) { v -> DoubleArray(WIDTH) { d -> table[d * VOCAB + v].toDouble() } }

internal fun projectVocabulary(matrix: FloatArray, vectors: Array<DoubleArray>): Array<DoubleArray> =
    projectVocabulary(DoubleArray(matrix.size) { matrix[it].toDouble() }, vectors)

/**
 * Transpose once per projection so the inner loop covers independent output lanes.
 * Preserve the reference double-precision accumulation order for each lane.
 */
internal fun projectVocabulary(matrix: DoubleArray, vectors: Array<DoubleArray>): Array<DoubleArray> {
    val columns = Array(WIDTH) { c -> DoubleArray(WIDTH) { r -> matrix[r * WIDTH + c] } }
    return Array(VOCAB) { v ->
        val vector = vectors[v]
        val out = DoubleArray(WIDTH)
        for (c in 0 until WIDTH) {
            val x = vector[c]
            val col = columns[c]
            for (r in 0 until WIDTH) out[r] += x * col[r]
        }
        out
    }
}

private fun embedding(word: FloatArray, meaning: FloatArray, descriptors: Array<DoubleArray>): Array<DoubleArray> {
    val projected = projectVocabulary(meaning, descriptors)
    for (v in 0 until VOCAB) {
        val row = projected[v]
        for (d in 0 until WIDTH) row[d] += word[d * VOCAB + v].toDouble()
    }
    return projected
}
