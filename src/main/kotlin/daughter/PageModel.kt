package daughter

private const val PAGE_BATCH = 4
private val PAGE_SCALE = 1.0 / Math.sqrt(WIDTH.toDouble())

/**
 * Follow the browser worker's arithmetic. Its intermediate values are doubles, but it
 * rounds each normalized log probability to float before temperature sampling.
 * Preserve the order of summands, including in attention and the pointer distribution.
 */
internal class PageModel(vocabulary: String, weights: DaughterWeights) : DaughterEngine(vocabulary) {
    private val input = weights.inputD
    private val bias = weights.bias2D
    private val positions = arrayOf(weights.pos0, weights.pos1, weights.ptrPos)
    private val diagonals = arrayOf(weights.pos0Rev, weights.pos1Rev, weights.ptrPosRev)
    private val outputT = Array(WIDTH) { d -> DoubleArray(VOCAB) { v -> weights.outputD[v][d] } }
    private val first = Array(2) { transposeSquare(weights.layers[it].first) }
    private val second = Array(2) { transposeSquare(weights.layers[it].second) }
    private val outputHeads = Array(2 * HEADS) { i ->
        transposeSquare(weights.layers[i / HEADS].heads[i % HEADS].o)
    }

    private class Table(head: DaughterWeights.Head, norm: Array<DoubleArray>) {
        val q = projectVocabulary(head.q, norm)
        val k = projectVocabulary(head.k, norm)
        val v = projectVocabulary(head.v, norm)
    }

    private val tables: Array<Table>
    private val query = Array(HEADS) { transposeSquare(weights.layers[1].heads[it].q) }
    private val key = Array(HEADS) { transposeSquare(weights.layers[1].heads[it].k) }
    private val value = Array(HEADS) { transposeSquare(weights.layers[1].heads[it].v) }
    private val pointerQ = transposeSquare(weights.pointerQ)
    private val pointerK = transposeSquare(weights.pointerK)

    init {
        val norm = Array(VOCAB) { w -> DoubleArray(WIDTH).also { pageNorm(input[w], it) } }
        tables = Array(HEADS) { Table(weights.layers[0].heads[it], norm) }
    }

    override fun context(): Session = Context()

    private inner class Context : Session {
        private val words = IntArray(PERIOD)
        private var size = 0
        private var maxSize = 0
        private val keys = Array(2 * HEADS + 1) { Array(WIDTH) { DoubleArray(PERIOD) } }
        private val values = Array(2 * HEADS) { Array(PERIOD) { DoubleArray(WIDTH) } }
        private val x = block()
        private val norm = block()
        private val q = block()
        private val k = block()
        private val v = block()
        private val mixed = block()
        private val tmp = block()
        private val buffers = arrayOf(x, norm, q, k, v, mixed, tmp)
        private val scores = DoubleArray(PERIOD)
        private val joint = DoubleArray(VOCAB + PERIOD)
        private val logp = FloatArray(VOCAB)
        private val probabilities = DoubleArray(VOCAB)

        private fun block() = Array(PAGE_BATCH) { DoubleArray(WIDTH) }

        override fun clear() {
            val touched = maxOf(size, maxSize)
            val keyTouched = minOf(PERIOD, touched + 1)
            size = 0
            maxSize = 0
            if (touched > 0) {
                words.fill(0, 0, touched)
                for (head in keys) for (col in head) col.fill(0.0, 0, keyTouched)
                for (head in values) for (pos in 0 until touched) head[pos].fill(0.0)
                scores.fill(0.0, 0, touched)
            }
            for (block in buffers) for (row in block) row.fill(0.0)
            joint.fill(0.0, 0, VOCAB + touched)
            logp.fill(0f)
            probabilities.fill(0.0)
        }

        override fun write(text: String) {
            // A rollover discards all state before the last half-window and rebuilds the rest.
            val count = text.codePointCount(0, text.length)
            val skip = if (size == 0 && count > PERIOD) ((count - HALF - 1) / HALF) * HALF else 0
            var i = text.offsetByCodePoints(0, skip)
            while (i < text.length) {
                if (size == PERIOD) rollover()
                var n = 0
                while (i < text.length && n < PAGE_BATCH && size + n < PERIOD) {
                    val cp = text.codePointAt(i)
                    i += Character.charCount(cp)
                    words[size + n++] = tokenId(cp)
                }
                advance(n, i == text.length)
            }
        }

        override fun write(word: Int) {
            if (size == PERIOD) rollover()
            words[size] = word
            advance(1, true)
        }

        private fun rollover() {
            System.arraycopy(words, HALF, words, 0, HALF)
            size = 0
            while (size < HALF) advance(PAGE_BATCH, false)
        }

        // Prompt and rollover tokens share weight reads. Each attention query can see
        // only its own prefix, even when later words have already been projected.
        private fun advance(n: Int, predict: Boolean) {
            maxSize = maxOf(maxSize, size + n)
            for (b in 0 until n) input[words[size + b]].copyInto(x[b])
            for (h in 0 until HEADS) {
                val t = tables[h]
                for (b in 0 until n) {
                    val pos = size + b
                    val word = words[pos]
                    attend(h, h, t.q[word], t.k[word], t.v[word], pos, mixed[b])
                }
                projectResidual(outputHeads[h], n)
            }
            feedForward(0, n)

            for (h in 0 until HEADS) {
                val slot = HEADS + h
                pageBatch(query[h], norm, q, n)
                pageBatch(key[h], norm, k, n)
                pageBatch(value[h], norm, v, n)
                for (b in 0 until n) attend(slot, h, q[b], k[b], v[b], size + b, mixed[b])
                projectResidual(outputHeads[slot], n)
            }
            feedForward(1, n)

            val pointer = keys[2 * HEADS]
            pageBatch(pointerK, norm, k, n)
            for (b in 0 until n) pageStoreKey(pointer, k[b], size + b)
            size += n
            if (predict) predictNext(pointer, norm[n - 1])
        }

        private fun predictNext(pointer: Array<DoubleArray>, last: DoubleArray) {
            val pos = size - 1
            pageProject(pointerQ, last, q[0])
            score(pointer, q[0], HEADS, pos)
            pageMix(outputT, last, WIDTH, joint, VOCAB)
            val row = bias[pos]
            for (i in 0 until VOCAB) joint[i] += row[i].toDouble()
            System.arraycopy(scores, 0, joint, VOCAB, size)
            pageSoftmax(joint, VOCAB + size)
            // Merge repeats only after joint normalization, in chronological order.
            for (i in 0 until size) joint[words[i]] += joint[VOCAB + i]
            for (i in 0 until VOCAB) logp[i] = Math.log(joint[i]).toFloat()
        }

        private fun projectResidual(matrix: Array<FloatArray>, n: Int) {
            pageBatch(matrix, mixed, tmp, n)
            for (b in 0 until n) {
                val row = x[b]
                val delta = tmp[b]
                for (i in 0 until WIDTH) row[i] += delta[i]
            }
        }

        private fun feedForward(layer: Int, n: Int) {
            for (b in 0 until n) pageNorm(x[b], norm[b])
            pageBatch(first[layer], norm, tmp, n)
            for (b in 0 until n) {
                val row = x[b]
                val delta = mixed[b]
                pageRelu(second[layer], tmp[b], delta)
                for (i in 0 until WIDTH) row[i] += delta[i]
                pageNorm(row, norm[b])
            }
        }

        private fun attend(
            slot: Int, h: Int, query: DoubleArray, key: DoubleArray, value: DoubleArray,
            pos: Int, out: DoubleArray,
        ) {
            val columns = keys[slot]
            value.copyInto(values[slot][pos])
            pageStoreKey(columns, key, pos)
            score(columns, query, h, pos)
            pageSoftmax(scores, pos + 1)
            pageMix(values[slot], scores, pos + 1, out, WIDTH)
        }

        private fun score(columns: Array<DoubleArray>, query: DoubleArray, h: Int, pos: Int) {
            pageMix(columns, query, WIDTH, scores, pos + 1)
            val diagonal = diagonals[h]
            val row = diagonal ?: positions[h]!![pos]
            val base = if (diagonal == null) 0 else PERIOD - 1 - pos
            for (i in 0..pos) scores[i] = scores[i] * PAGE_SCALE + row[base + i]
        }

        override fun logProbs(): FloatArray {
            check(size > 0) { "Nothing written yet" }
            return logp.copyOf()
        }

        override fun sampleNext(temperature: Double, draw01: Double): Int {
            check(size > 0) { "Nothing written yet" }
            var best = 0
            for (i in 2 until VOCAB) if (logp[i] > logp[best]) best = i
            val max = logp[best].toDouble()
            var total = 0.0
            for (i in 0 until VOCAB) {
                val p = if (i == UNKNOWN) 0.0 else Math.exp((logp[i].toDouble() - max) / temperature)
                probabilities[i] = p
                total += p
            }
            check(total.isFinite() && total > 0.0) { "Invalid model probabilities" }
            var draw = draw01 * total
            for (i in 0 until VOCAB) {
                draw -= probabilities[i]
                if (draw < 0.0) return i
            }
            return best
        }
    }
}

internal fun pageNorm(x: DoubleArray, out: DoubleArray) {
    var sum = 0.0
    for (i in 0 until WIDTH) sum += x[i] * x[i]
    val norm = Math.sqrt(sum / WIDTH + 1e-6)
    for (i in 0 until WIDTH) out[i] = x[i] / norm
}

internal fun pageSoftmax(x: DoubleArray, len: Int) {
    var max = x[0]
    for (i in 1 until len) if (x[i] > max) max = x[i]
    var sum = 0.0
    for (i in 0 until len) {
        val w = Math.exp(x[i] - max)
        x[i] = w
        sum += w
    }
    for (i in 0 until len) x[i] /= sum
}

internal fun pageStoreKey(columns: Array<DoubleArray>, k: DoubleArray, pos: Int) {
    // The top half of a key belongs to the following position. Position zero stays zero.
    if (pos + 1 < PERIOD) for (i in 0 until HALF) columns[i][pos + 1] = k[i]
    for (i in HALF until WIDTH) columns[i][pos] = k[i]
}

// Unroll across inputs but keep every multiply and add separate and left associative.
// The inner loop lets C2 operate on independent output rows in parallel.
internal fun pageProject(w: Array<FloatArray>, x: DoubleArray, y: DoubleArray) {
    y.fill(0.0)
    var c = 0
    while (c < WIDTH) {
        val a = x[c]; val b = x[c + 1]; val d = x[c + 2]; val e = x[c + 3]
        val w0 = w[c]; val w1 = w[c + 1]; val w2 = w[c + 2]; val w3 = w[c + 3]
        for (i in 0 until WIDTH) y[i] = y[i] + a * w0[i] + b * w1[i] + d * w2[i] + e * w3[i]
        c += 4
    }
}

// Four tokens share each pair of converted weights. No fused or regrouped additions.
internal fun pageBatch(w: Array<FloatArray>, x: Array<DoubleArray>, y: Array<DoubleArray>, n: Int) {
    if (n != PAGE_BATCH) {
        for (b in 0 until n) pageProject(w, x[b], y[b])
        return
    }
    val x0 = x[0]; val x1 = x[1]; val x2 = x[2]; val x3 = x[3]
    val y0 = y[0]; val y1 = y[1]; val y2 = y[2]; val y3 = y[3]
    y0.fill(0.0); y1.fill(0.0); y2.fill(0.0); y3.fill(0.0)
    var c = 0
    while (c < WIDTH) {
        val x00 = x0[c]; val x01 = x0[c + 1]
        val x10 = x1[c]; val x11 = x1[c + 1]
        val x20 = x2[c]; val x21 = x2[c + 1]
        val x30 = x3[c]; val x31 = x3[c + 1]
        val w0 = w[c]; val w1 = w[c + 1]
        for (i in 0 until WIDTH) {
            val a = w0[i].toDouble()
            val b = w1[i].toDouble()
            y0[i] = y0[i] + x00 * a + x01 * b
            y1[i] = y1[i] + x10 * a + x11 * b
            y2[i] = y2[i] + x20 * a + x21 * b
            y3[i] = y3[i] + x30 * a + x31 * b
        }
        c += 2
    }
}

internal fun pageRelu(w: Array<FloatArray>, x: DoubleArray, y: DoubleArray) {
    y.fill(0.0)
    for (c in 0 until WIDTH) {
        val a = x[c]
        if (a <= 0.0) continue
        val col = w[c]
        for (i in 0 until WIDTH) y[i] += a * col[i]
    }
}

internal fun pageMix(w: Array<DoubleArray>, x: DoubleArray, count: Int, y: DoubleArray, len: Int) {
    y.fill(0.0, 0, len)
    var c = 0
    while (c + 3 < count) {
        val a = x[c]; val b = x[c + 1]; val d = x[c + 2]; val e = x[c + 3]
        val w0 = w[c]; val w1 = w[c + 1]; val w2 = w[c + 2]; val w3 = w[c + 3]
        for (i in 0 until len) y[i] = y[i] + a * w0[i] + b * w1[i] + d * w2[i] + e * w3[i]
        c += 4
    }
    while (c < count) {
        val a = x[c]
        val col = w[c]
        for (i in 0 until len) y[i] += a * col[i]
        c++
    }
}
