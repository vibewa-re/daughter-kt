package daughter

import java.util.Arrays

private const val QKV_OUT = HEADS * 3 * WIDTH // 768
private const val HEAD_OUT = VOCAB + 2 * WIDTH // 640: [output(384), ptrQ*scale(128), ptrK(128)]
private const val DYN_SLOTS = HEADS + 1 // 3 dynamic K-cache slots: Layer1 Head0, Layer1 Head1, Pointer
private const val INV_SQRT_WIDTH = 0.08838834764831845 // 1.0 / sqrt(128.0)

// 256-entry table for scalar fast exp(x) on x <= 0 (used in pointer logAddExp), max rel err ~3.3e-9.
internal val EXP_TAB = DoubleArray(256) { Math.pow(2.0, it / 256.0) }
internal const val EXP_SCALE_256 = 369.32993046757463 // 256.0 / ln(2)
internal const val EXP_INV_SCALE_256 = 0.0027076061740622864 // ln(2) / 256.0

// Minimax polynomial constants for AVX2-vectorized FP32 exp on [-87, 0] with nearest-int range reduction.
private const val LOG2E_F = 1.4426950408889634f
private const val LN2_HI_F = 0.693359375f
private const val LN2_LO_F = -2.12194440e-4f
private const val EXP_C1 = 1.9875691500e-4f
private const val EXP_C2 = 1.3981999507e-3f
private const val EXP_C3 = 8.3334519073e-3f
private const val EXP_C4 = 4.1665795894e-2f
private const val EXP_C5 = 1.6666665459e-1f
private const val EXP_C6 = 5.0000001201e-1f

/**
 * The network from the page's worker script. Weights are read-only after construction, so one
 * instance can serve many threads; all mutable state lives in [Context].
 *
 * Algebraic and layout optimizations (all mathematically equivalent to the reference model):
 * 1. Attention `O * V` projections are fused into a single `OV` matrix per head (no nonlinearity
 *    between `V` and `O`), eliminating all 4 output projections and intermediate buffers.
 * 2. Layer 0 attention depends solely on the 384-token vocabulary embeddings, so its `OV` vectors
 *    and `Q·K` split dot-product tables are precomputed at load time.
 * 3. Remaining weight matrices are stored transposed as 2D `Array<FloatArray>` so HotSpot C2
 *    auto-vectorizes column-major SAXPY and 4-token-blocked GEMM loops into AVX2 FMA.
 * 4. FFN down-projections exploit ~83% ReLU zero-sparsity via compact 8/4-column accumulation.
 * 5. Softmax and sampling use AVX2-vectorized split FP32 exp and in-place pointer `logAddExp`.
 * 6. Prefill and context-window rollovers skip unneeded output logits and run batched GEMM.
 */
internal class Model(vocabulary: String, weights: DaughterWeights) : DaughterEngine(vocabulary) {
    private val bias2D = weights.bias2D
    private val input: Array<FloatArray> // [384][128]

    // Layer 0 precomputed vocabulary tables (eliminates Layer 0 Q, K, V, O matmuls & K·Q dots).
    private val l0Ov0: Array<FloatArray> // [384][128]
    private val l0Ov1: Array<FloatArray> // [384][128]
    private val l0TopDot0: Array<FloatArray> // [384][384]
    private val l0BotDot0: Array<FloatArray> // [384][384]
    private val l0TopDot1: Array<FloatArray> // [384][384]
    private val l0BotDot1: Array<FloatArray> // [384][384]
    private val l0FirstT: Array<FloatArray> // [128][128]
    private val l0SecondT: Array<FloatArray> // [128][128]

    // Layer 1 weights (O*V fused into V inside l1QkvT; no separate O projection).
    private val l1QkvT: Array<FloatArray> // [128][768]: [q0*scale, k0, ov0, q1*scale, k1, ov1]
    private val l1FirstT: Array<FloatArray> // [128][128]
    private val l1SecondT: Array<FloatArray> // [128][128]

    private val pos0Rev = weights.pos0Rev
    private val pos1Rev = weights.pos1Rev
    private val ptrPosRev = weights.ptrPosRev
    private val pos0 = weights.pos0
    private val pos1 = weights.pos1
    private val ptrPos = weights.ptrPos

    // Final head weights.
    private val headT: Array<FloatArray> // [128][640]: [output(384), ptrQ*scale(128), ptrK(128)]
    private val ptrKT: Array<FloatArray> // [128][128]: ptrK alone for prefill/rollover

    init {
        val inputD = weights.inputD
        input = Array(VOCAB) { v -> FloatArray(WIDTH) { i -> inputD[v][i].toFloat() } }
        val outputD = weights.outputD
        val normInputD = Array(VOCAB) { v -> rmsNormD(inputD[v]) }

        // Layer 0
        l0FirstT = transposeSquare(weights.layers[0].first)
        l0SecondT = transposeSquare(weights.layers[0].second)
        val l0Heads = Array(HEADS) { h ->
            val head = weights.layers[0].heads[h]
            val q = head.q
            val k = head.k
            val ov = matMulSquareD(head.o, head.v)
            val projected = projectVocabulary(ov, normInputD)
            val ovTable = Array(VOCAB) { w -> FloatArray(WIDTH) { i -> projected[w][i].toFloat() } }
            val qTable = projectVocabulary(q, normInputD)
            for (row in qTable) for (i in 0 until WIDTH) row[i] *= INV_SQRT_WIDTH
            val kTable = projectVocabulary(k, normInputD)
            val topDot = computeHalfDots(qTable, kTable, 0, HALF)
            val botDot = computeHalfDots(qTable, kTable, HALF, WIDTH)
            Triple(ovTable, topDot, botDot)
        }
        l0Ov0 = l0Heads[0].first
        l0TopDot0 = l0Heads[0].second
        l0BotDot0 = l0Heads[0].third
        l0Ov1 = l0Heads[1].first
        l0TopDot1 = l0Heads[1].second
        l0BotDot1 = l0Heads[1].third

        // Layer 1 (fuse O*V into V inside l1QkvT)
        l1FirstT = transposeSquare(weights.layers[1].first)
        l1SecondT = transposeSquare(weights.layers[1].second)
        l1QkvT = Array(WIDTH) { FloatArray(QKV_OUT) }
        for (h in 0 until HEADS) {
            val head = weights.layers[1].heads[h]
            val q = head.q
            val k = head.k
            val ov = matMulSquareD(head.o, head.v)
            val qOff = h * 3 * WIDTH
            val kOff = qOff + WIDTH
            val ovOff = kOff + WIDTH
            for (r in 0 until WIDTH) {
                val rowBase = r * WIDTH
                for (c in 0 until WIDTH) {
                    val col = l1QkvT[c]
                    col[qOff + r] = (q[rowBase + c].toDouble() * INV_SQRT_WIDTH).toFloat()
                    col[kOff + r] = k[rowBase + c]
                    col[ovOff + r] = ov[rowBase + c].toFloat()
                }
            }
        }

        // Pointer + fused output head
        val pq = weights.pointerQ
        val pk = weights.pointerK
        ptrKT = transposeSquare(pk)
        headT = Array(WIDTH) { c ->
            val col = FloatArray(HEAD_OUT)
            for (v in 0 until VOCAB) col[v] = outputD[v][c].toFloat()
            for (r in 0 until WIDTH) {
                col[VOCAB + r] = (pq[r * WIDTH + c].toDouble() * INV_SQRT_WIDTH).toFloat()
                col[VOCAB + WIDTH + r] = pk[r * WIDTH + c]
            }
            col
        }
    }

    override fun context(): Context = Context()

    /** Text read so far, as cached keys and values for up to [PERIOD] characters. */
    inner class Context : Session {
        internal val words = IntArray(PERIOD)
        private val l0Vals0 = Array(PERIOD) { l0Ov0[0] }
        private val l0Vals1 = Array(PERIOD) { l0Ov1[0] }
        private val keys = Array(DYN_SLOTS) { Array(WIDTH) { FloatArray(PERIOD) } }
        private val l1Vals = Array(HEADS) { Array(PERIOD) { FloatArray(WIDTH) } }
        private val carried = Array(DYN_SLOTS) { FloatArray(HALF) }
        internal var size = 0
        private var hasLogits = false

        // Per-step reusable scratch buffers (zero allocations during generation).
        private val x = FloatArray(WIDTH)
        private val norm = FloatArray(WIDTH)
        private val qkvOut = FloatArray(QKV_OUT)
        private val hidden = FloatArray(WIDTH)
        private val nzIdx = IntArray(WIDTH)
        private val nzVal = FloatArray(WIDTH)
        private val scores = FloatArray(PERIOD)
        private val attnW = FloatArray(PERIOD)
        private val headOut = FloatArray(HEAD_OUT) // [0..383] also holds unnormLogP in-place!
        private val expPow2 = IntArray(VOCAB)
        private val expPoly = FloatArray(VOCAB)
        private val sampleW = FloatArray(VOCAB)
        private val sampleBlockSums = DoubleArray(VOCAB / 16)
        // Even a full supplementary-plane prompt with a prepended '~' fits the wiped buffer.
        private val promptBuf = IntArray(2 * Daughter.MAX_PROMPT + 1)

        // Batched prefill / rollover scratch buffers (allocated lazily on first batch >= 4).
        private var batchX: Array<FloatArray>? = null
        private var batchNorm: Array<FloatArray>? = null
        private var batchQkv: Array<FloatArray>? = null
        private var batchHidden: Array<FloatArray>? = null
        private var batchRowsUsed = 0

        private fun ensureBatchBuffers() {
            if (batchX == null) {
                batchX = Array(PERIOD) { FloatArray(WIDTH) }
                batchNorm = Array(PERIOD) { FloatArray(WIDTH) }
                batchQkv = Array(PERIOD) { FloatArray(QKV_OUT) }
                batchHidden = Array(PERIOD) { FloatArray(WIDTH) }
            }
        }

        override fun clear() {
            size = 0
            hasLogits = false
            Arrays.fill(words, 0)
            Arrays.fill(promptBuf, 0)
            // These references encode the token sequence. Reset them without modifying the model tables.
            l0Vals0.fill(l0Ov0[0])
            l0Vals1.fill(l0Ov1[0])
            for (s in 0 until DYN_SLOTS) {
                carried[s].fill(0f)
                for (column in keys[s]) column.fill(0f)
            }
            for (head in l1Vals) for (row in head) row.fill(0f)
            x.fill(0f)
            norm.fill(0f)
            qkvOut.fill(0f)
            hidden.fill(0f)
            nzIdx.fill(0)
            nzVal.fill(0f)
            scores.fill(0f)
            attnW.fill(0f)
            headOut.fill(0f)
            expPow2.fill(0)
            expPoly.fill(0f)
            sampleW.fill(0f)
            sampleBlockSums.fill(0.0)
            for (b in 0 until batchRowsUsed) {
                batchX!![b].fill(0f)
                batchNorm!![b].fill(0f)
                batchQkv!![b].fill(0f)
                batchHidden!![b].fill(0f)
            }
            batchRowsUsed = 0
        }

        override fun write(text: String) {
            val len = text.length
            if (len == 0) return
            val buf = if (len <= promptBuf.size) promptBuf else IntArray(len)
            var count = 0
            var i = 0
            while (i < len) {
                val cp = text.codePointAt(i)
                buf[count++] = tokenId(cp)
                i += Character.charCount(cp)
            }
            if (count == 0) return

            if (size == 0) {
                val start = if (count > PERIOD) ((count - HALF - 1) / HALF) * HALF else 0
                val n = count - start
                if (n >= 4) {
                    stepBatch(buf, start, n, needLastLogits = true)
                } else {
                    for (j in 0 until n) step(buf[start + j], needLogits = (j == n - 1))
                }
            } else {
                for (j in 0 until count) write(buf[j], needLogits = (j == count - 1))
            }
        }

        override fun write(word: Int) {
            write(word, needLogits = true)
        }

        private fun write(word: Int, needLogits: Boolean) {
            if (size == PERIOD) {
                System.arraycopy(words, HALF, words, 0, HALF)
                size = 0
                for (s in 0 until DYN_SLOTS) Arrays.fill(carried[s], 0f)
                stepBatch(words, 0, HALF, needLastLogits = false)
            }
            step(word, needLogits)
        }

        /** Log probabilities for the next character (exact normalized, computed on demand). */
        override fun logProbs(): FloatArray {
            check(hasLogits) { "Nothing written yet" }
            val ho = headOut
            var max = Double.NEGATIVE_INFINITY
            for (i in 0 until VOCAB) {
                val v = ho[i].toDouble()
                if (v > max) max = v
            }
            var sum = 0.0
            for (i in 0 until VOCAB) sum += Math.exp(ho[i].toDouble() - max)
            val logZ = max + Math.log(sum)
            return FloatArray(VOCAB) { (ho[it].toDouble() - logZ).toFloat() }
        }

        /** Samples the next token directly from in-place unnormalized log-probs using AVX2 exp. */
        override fun sampleNext(temperature: Double, draw01: Double): Int {
            check(hasLogits) { "Nothing written yet" }
            val ho = headOut
            var max = ho[0]
            var maxIdx = 0
            for (i in 2 until VOCAB) {
                val v = ho[i]
                if (v > max) {
                    max = v
                    maxIdx = i
                }
            }
            val invTF = (1.0 / temperature).toFloat()
            val w = sampleW
            expVecF32Split(ho, expPow2, expPoly, w, VOCAB, max, invTF)
            w[UNKNOWN] = 0f

            val blocks = sampleBlockSums
            var total = 0.0
            var b = 0
            var i = 0
            while (i < VOCAB) {
                val s0 = (w[i].toDouble() + w[i + 1].toDouble()) + (w[i + 2].toDouble() + w[i + 3].toDouble())
                val s1 = (w[i + 4].toDouble() + w[i + 5].toDouble()) + (w[i + 6].toDouble() + w[i + 7].toDouble())
                val s2 = (w[i + 8].toDouble() + w[i + 9].toDouble()) + (w[i + 10].toDouble() + w[i + 11].toDouble())
                val s3 = (w[i + 12].toDouble() + w[i + 13].toDouble()) + (w[i + 14].toDouble() + w[i + 15].toDouble())
                val bSum = (s0 + s1) + (s2 + s3)
                blocks[b++] = bSum
                total += bSum
                i += 16
            }
            check(total.isFinite() && total > 0.0) { "Invalid model probabilities" }
            var draw = draw01 * total
            for (blk in 0 until blocks.size) {
                val bs = blocks[blk]
                if (draw < bs) {
                    val base = blk shl 4
                    val end = base + 16
                    for (idx in base until end) {
                        draw -= w[idx].toDouble()
                        if (draw < 0.0) return idx
                    }
                    return end - 1
                }
                draw -= bs
            }
            return maxIdx
        }

        private fun step(word: Int, needLogits: Boolean) {
            val now = size
            val wds = words
            wds[now] = word
            val curSize = now + 1
            size = curSize

            val xBuf = x
            val normBuf = norm
            val qkvBuf = qkvOut
            val hidBuf = hidden
            val scBuf = scores
            val awBuf = attnW

            System.arraycopy(input[word], 0, xBuf, 0, WIDTH)

            // === Layer 0 (precomputed Q·K tables & OV vectors, zero Q/K/V/O matmuls!) ===
            l0Vals0[now] = l0Ov0[word]
            l0Vals1[now] = l0Ov1[word]
            l0HeadAdd(l0TopDot0[word], l0BotDot0[word], pos0Rev, pos0, now, wds, l0Vals0, curSize, scBuf, awBuf, xBuf)
            l0HeadAdd(l0TopDot1[word], l0BotDot1[word], pos1Rev, pos1, now, wds, l0Vals1, curSize, scBuf, awBuf, xBuf)

            rmsNorm(xBuf, normBuf)
            matvec128x128U8Fma(l0FirstT, normBuf, hidBuf)
            matvecAddSparseRelu128(l0SecondT, hidBuf, xBuf, nzIdx, nzVal)

            // === Layer 1 (O*V fused into V inside l1QkvT; no separate O projection!) ===
            rmsNorm(xBuf, normBuf)
            matvec768U8Fma(l1QkvT, normBuf, qkvBuf)

            l1HeadAdd(0, qkvBuf, 0, WIDTH, 2 * WIDTH, pos0Rev, pos0, now, curSize, scBuf, awBuf, xBuf)
            l1HeadAdd(1, qkvBuf, 3 * WIDTH, 4 * WIDTH, 5 * WIDTH, pos1Rev, pos1, now, curSize, scBuf, awBuf, xBuf)

            rmsNorm(xBuf, normBuf)
            matvec128x128U8Fma(l1FirstT, normBuf, hidBuf)
            matvecAddSparseRelu128(l1SecondT, hidBuf, xBuf, nzIdx, nzVal)

            // === Final Head + Pointer ===
            rmsNorm(xBuf, normBuf)
            val ptrSlot = HEADS
            if (!needLogits) {
                matvec128x128U8Fma(ptrKT, normBuf, hidBuf)
                updateKeyCache(ptrSlot, hidBuf, 0, now)
                hasLogits = false
                return
            }

            val ho = headOut
            matvec640BiasU8Fma(headT, normBuf, bias2D[now], ho)
            updateKeyCache(ptrSlot, ho, VOCAB + WIDTH, now)

            val ppr = ptrPosRev
            if (ppr != null) {
                attentionScoresRevU8Fma(keys[ptrSlot], ho, VOCAB, ppr, (PERIOD - 1) - now, scBuf, curSize)
            } else {
                attentionScoresU8Fma(keys[ptrSlot], ho, VOCAB, ptrPos!![now], scBuf, curSize)
            }

            // In-place logAddExp merge of pointer scores directly onto ho[0..383].
            mergePointerScores(ho, scBuf, wds, curSize)
            hasLogits = true
        }

        private fun l0HeadAdd(
            topRow: FloatArray,
            botRow: FloatArray,
            posRev: FloatArray?,
            posMat: Array<FloatArray>?,
            now: Int,
            wds: IntArray,
            vals: Array<FloatArray>,
            curSize: Int,
            scBuf: FloatArray,
            awBuf: FloatArray,
            xBuf: FloatArray,
        ) {
            var prevW = wds[0]
            var max: Float
            if (posRev != null) {
                val base = (PERIOD - 1) - now
                val s0 = posRev[base] + botRow[prevW]
                scBuf[0] = s0
                max = s0
                for (t in 1 until curSize) {
                    val curW = wds[t]
                    val s = posRev[base + t] + topRow[prevW] + botRow[curW]
                    prevW = curW
                    scBuf[t] = s
                    if (s > max) max = s
                }
            } else {
                val posRow = posMat!![now]
                val s0 = posRow[0] + botRow[prevW]
                scBuf[0] = s0
                max = s0
                for (t in 1 until curSize) {
                    val curW = wds[t]
                    val s = posRow[t] + topRow[prevW] + botRow[curW]
                    prevW = curW
                    scBuf[t] = s
                    if (s > max) max = s
                }
            }
            softmaxInto(scBuf, awBuf, curSize, max)
            valueMixAdd128U8Fma(vals, awBuf, curSize, xBuf)
        }

        private fun l1HeadAdd(
            slot: Int,
            qkvBuf: FloatArray,
            qOff: Int,
            kOff: Int,
            ovOff: Int,
            posRev: FloatArray?,
            posMat: Array<FloatArray>?,
            now: Int,
            curSize: Int,
            scBuf: FloatArray,
            awBuf: FloatArray,
            xBuf: FloatArray,
        ) {
            updateKeyCache(slot, qkvBuf, kOff, now)
            System.arraycopy(qkvBuf, ovOff, l1Vals[slot][now], 0, WIDTH)

            if (posRev != null) {
                attentionScoresRevU8Fma(keys[slot], qkvBuf, qOff, posRev, (PERIOD - 1) - now, scBuf, curSize)
            } else {
                attentionScoresU8Fma(keys[slot], qkvBuf, qOff, posMat!![now], scBuf, curSize)
            }

            var max = scBuf[0]
            for (t in 1 until curSize) {
                val s = scBuf[t]
                if (s > max) max = s
            }
            softmaxInto(scBuf, awBuf, curSize, max)
            valueMixAdd128U8Fma(l1Vals[slot], awBuf, curSize, xBuf)
        }

        private fun softmaxInto(scBuf: FloatArray, awBuf: FloatArray, curSize: Int, max: Float) {
            if (curSize >= 8) {
                expVecF32Split(scBuf, expPow2, expPoly, awBuf, curSize, max, 1.0f)
                var sum = 0.0
                for (t in 0 until curSize) sum += awBuf[t].toDouble()
                val invSum = (1.0 / sum).toFloat()
                for (t in 0 until curSize) awBuf[t] *= invSum
            } else {
                var sum = 0.0
                val maxD = max.toDouble()
                for (t in 0 until curSize) {
                    val e = fastExpNeg(scBuf[t].toDouble() - maxD)
                    awBuf[t] = e.toFloat()
                    sum += e
                }
                val invSum = (1.0 / sum).toFloat()
                for (t in 0 until curSize) awBuf[t] *= invSum
            }
        }

        private fun updateKeyCache(slot: Int, kSrc: FloatArray, kOff: Int, now: Int) {
            val kMat = keys[slot]
            val car = carried[slot]
            for (i in 0 until HALF) {
                kMat[i][now] = car[i]
                car[i] = kSrc[kOff + i]
            }
            for (i in HALF until WIDTH) {
                kMat[i][now] = kSrc[kOff + i]
            }
        }

        private fun stepBatch(tokens: IntArray, start: Int, count: Int, needLastLogits: Boolean) {
            ensureBatchBuffers()
            batchRowsUsed = maxOf(batchRowsUsed, count)
            val bx = batchX!!
            val bn = batchNorm!!
            val bqkv = batchQkv!!
            val bhid = batchHidden!!
            val wds = words
            val scBuf = scores
            val awBuf = attnW

            // === Layer 0 (zero Q/K/V/O GEMMs!) ===
            for (b in 0 until count) {
                val w = tokens[start + b]
                wds[b] = w
                l0Vals0[b] = l0Ov0[w]
                l0Vals1[b] = l0Ov1[w]
                System.arraycopy(input[w], 0, bx[b], 0, WIDTH)
            }
            for (b in 0 until count) {
                val w = wds[b]
                val curSize = b + 1
                l0HeadAdd(l0TopDot0[w], l0BotDot0[w], pos0Rev, pos0, b, wds, l0Vals0, curSize, scBuf, awBuf, bx[b])
                l0HeadAdd(l0TopDot1[w], l0BotDot1[w], pos1Rev, pos1, b, wds, l0Vals1, curSize, scBuf, awBuf, bx[b])
            }
            for (b in 0 until count) rmsNorm(bx[b], bn[b])
            gemmB4U2Fma(l0FirstT, bn, bhid, count, WIDTH, WIDTH)
            for (b in 0 until count) {
                matvecAddSparseRelu128(l0SecondT, bhid[b], bx[b], nzIdx, nzVal)
            }

            // === Layer 1 (O*V fused into l1QkvT; no O GEMM!) ===
            for (b in 0 until count) rmsNorm(bx[b], bn[b])
            gemmB4U2Fma(l1QkvT, bn, bqkv, count, WIDTH, QKV_OUT)

            for (h in 0 until HEADS) {
                val qOff = h * 3 * WIDTH
                val kOff = qOff + WIDTH
                val ovOff = kOff + WIDTH
                val pRev = if (h == 0) pos0Rev else pos1Rev
                val pMat = if (h == 0) pos0 else pos1
                val kMat = keys[h]
                val vMat = l1Vals[h]
                val car = carried[h]

                for (b in 0 until count) {
                    val qkvB = bqkv[b]
                    System.arraycopy(qkvB, ovOff, vMat[b], 0, WIDTH)
                    if (b == 0) {
                        for (i in 0 until HALF) kMat[i][0] = 0f
                    } else {
                        val prevQkv = bqkv[b - 1]
                        for (i in 0 until HALF) kMat[i][b] = prevQkv[kOff + i]
                    }
                    for (i in HALF until WIDTH) kMat[i][b] = qkvB[kOff + i]
                }
                System.arraycopy(bqkv[count - 1], kOff, car, 0, HALF)

                for (b in 0 until count) {
                    val curSize = b + 1
                    if (pRev != null) {
                        attentionScoresRevU8Fma(kMat, bqkv[b], qOff, pRev, (PERIOD - 1) - b, scBuf, curSize)
                    } else {
                        attentionScoresU8Fma(kMat, bqkv[b], qOff, pMat!![b], scBuf, curSize)
                    }
                    var max = scBuf[0]
                    for (t in 1 until curSize) {
                        val s = scBuf[t]
                        if (s > max) max = s
                    }
                    softmaxInto(scBuf, awBuf, curSize, max)
                    valueMixAdd128U8Fma(vMat, awBuf, curSize, bx[b])
                }
            }

            for (b in 0 until count) rmsNorm(bx[b], bn[b])
            gemmB4U2Fma(l1FirstT, bn, bhid, count, WIDTH, WIDTH)
            for (b in 0 until count) {
                matvecAddSparseRelu128(l1SecondT, bhid[b], bx[b], nzIdx, nzVal)
            }

            // === Final Head + Pointer ===
            size = count
            for (b in 0 until count) rmsNorm(bx[b], bn[b])

            val ptrSlot = HEADS
            val ptrKMat = keys[ptrSlot]
            val ptrCar = carried[ptrSlot]
            if (!needLastLogits) {
                gemmB4U2Fma(ptrKT, bn, bhid, count, WIDTH, WIDTH)
                for (b in 0 until count) {
                    val kb = bhid[b]
                    if (b == 0) {
                        for (i in 0 until HALF) ptrKMat[i][0] = 0f
                    } else {
                        val prevK = bhid[b - 1]
                        for (i in 0 until HALF) ptrKMat[i][b] = prevK[i]
                    }
                    for (i in HALF until WIDTH) ptrKMat[i][b] = kb[i]
                }
                System.arraycopy(bhid[count - 1], 0, ptrCar, 0, HALF)
                hasLogits = false
                return
            }

            val last = count - 1
            gemmB4U2Fma(ptrKT, bn, bhid, last, WIDTH, WIDTH)
            for (b in 0 until last) {
                val kb = bhid[b]
                if (b == 0) {
                    for (i in 0 until HALF) ptrKMat[i][0] = 0f
                } else {
                    val prevK = bhid[b - 1]
                    for (i in 0 until HALF) ptrKMat[i][b] = prevK[i]
                }
                for (i in HALF until WIDTH) ptrKMat[i][b] = kb[i]
            }

            val ho = headOut
            matvec640BiasU8Fma(headT, bn[last], bias2D[last], ho)

            val prevK = bhid[last - 1]
            for (i in 0 until HALF) {
                ptrKMat[i][last] = prevK[i]
                ptrCar[i] = ho[VOCAB + WIDTH + i]
            }
            for (i in HALF until WIDTH) {
                ptrKMat[i][last] = ho[VOCAB + WIDTH + i]
            }

            val ppr = ptrPosRev
            if (ppr != null) {
                attentionScoresRevU8Fma(ptrKMat, ho, VOCAB, ppr, (PERIOD - 1) - last, scBuf, count)
            } else {
                attentionScoresU8Fma(ptrKMat, ho, VOCAB, ptrPos!![last], scBuf, count)
            }
            mergePointerScores(ho, scBuf, wds, count)
            hasLogits = true
        }
    }
}

private fun matMulSquareD(a: FloatArray, b: FloatArray): DoubleArray {
    val out = DoubleArray(WIDTH * WIDTH)
    for (r in 0 until WIDTH) {
        val aRow = r * WIDTH
        val oRow = r * WIDTH
        for (k in 0 until WIDTH) {
            val av = a[aRow + k].toDouble()
            val bRow = k * WIDTH
            for (c in 0 until WIDTH) {
                out[oRow + c] += av * b[bRow + c].toDouble()
            }
        }
    }
    return out
}

private fun rmsNormD(x: DoubleArray): DoubleArray {
    var ss = 0.0
    for (i in 0 until WIDTH) ss += x[i] * x[i]
    val inv = 1.0 / Math.sqrt(ss / WIDTH + 1e-6)
    return DoubleArray(WIDTH) { x[it] * inv }
}

private fun computeHalfDots(
    qTable: Array<DoubleArray>,
    kTable: Array<DoubleArray>,
    from: Int,
    to: Int,
): Array<FloatArray> {
    val len = to - from
    val kT = Array(len) { i -> DoubleArray(VOCAB) { b -> kTable[b][from + i] } }
    return Array(VOCAB) { a ->
        val qa = qTable[a]
        val acc = DoubleArray(VOCAB)
        for (i in 0 until len) {
            val qv = qa[from + i]
            val ki = kT[i]
            for (b in 0 until VOCAB) acc[b] += qv * ki[b]
        }
        FloatArray(VOCAB) { acc[it].toFloat() }
    }
}

// Hot kernels are `internal` (not `private`) so calls from inner class Model.Context compile
// directly without Kotlin synthetic `access$...` bridge methods.

internal fun fastExpNeg(x: Double): Double {
    if (x < -700.0) return 0.0
    val t = x * EXP_SCALE_256
    val n = (t + 1048576.0).toInt() - 1048576
    val r = (t - n) * EXP_INV_SCALE_256
    val pow2 = java.lang.Double.longBitsToDouble((1023L + (n shr 8)) shl 52)
    return pow2 * EXP_TAB[n and 255] * (1.0 + r * (1.0 + 0.5 * r))
}

/** Fast exact ln(1 + x) on x in [0, 1] via atanh series (max err ~9.6e-8, zero libm calls). */
internal fun fastLog1p(x: Double): Double {
    val u = x / (2.0 + x)
    val u2 = u * u
    return 2.0 * u * (
        1.0 + u2 * (
            0.3333333333333333 + u2 * (
                0.2 + u2 * (
                    0.14285714285714285 + u2 * (
                        0.1111111111111111 + u2 * 0.09090909090909091
                    )
                )
            )
        )
    )
}

internal fun mergePointerScores(ho: FloatArray, scBuf: FloatArray, wds: IntArray, curSize: Int) {
    for (t in 0 until curSize) {
        val w = wds[t]
        val a = ho[w].toDouble()
        val b = scBuf[t].toDouble()
        if (a >= b) {
            val diff = b - a
            if (diff > -12.0) {
                ho[w] = (a + fastLog1p(fastExpNeg(diff))).toFloat()
            } else if (diff > -18.0) {
                ho[w] = (a + fastExpNeg(diff)).toFloat()
            }
        } else {
            val diff = a - b
            ho[w] = when {
                diff > -12.0 -> (b + fastLog1p(fastExpNeg(diff))).toFloat()
                diff > -18.0 -> (b + fastExpNeg(diff)).toFloat()
                else -> b.toFloat()
            }
        }
    }
}

/**
 * AVX2-vectorizable FP32 exp((input[i] - max) * scale) for non-positive inputs.
 * Splitting the bit-reinterpretation into a second loop lets HotSpot C2 SuperWord vectorize both loops.
 */
internal fun expVecF32Split(
    input: FloatArray,
    pow2Bits: IntArray,
    polyOut: FloatArray,
    out: FloatArray,
    len: Int,
    max: Float,
    scale: Float,
) {
    for (i in 0 until len) {
        val x = Math.min(0.0f, Math.max(-87.0f, (input[i] - max) * scale))
        // Nearest-integer range reduction keeps |r| <= ln(2)/2 (~6e-8 max relative error).
        val n = (x * LOG2E_F + 128.5f).toInt() - 128
        pow2Bits[i] = (n + 127) shl 23
        val fn = n.toFloat()
        val r = (x - fn * LN2_HI_F) - fn * LN2_LO_F
        val p = ((((EXP_C1 * r + EXP_C2) * r + EXP_C3) * r + EXP_C4) * r + EXP_C5) * r + EXP_C6
        polyOut[i] = p * (r * r) + r + 1.0f
    }
    for (i in 0 until len) {
        out[i] = polyOut[i] * java.lang.Float.intBitsToFloat(pow2Bits[i])
    }
}

internal fun rmsNorm(x: FloatArray, out: FloatArray) {
    var ss = 0.0
    for (i in 0 until WIDTH) {
        val v = x[i].toDouble()
        ss += v * v
    }
    val inv = (1.0 / Math.sqrt(ss * (1.0 / WIDTH) + 1e-6)).toFloat()
    for (i in 0 until WIDTH) out[i] = x[i] * inv
}

internal fun attentionScoresRevU8Fma(
    kMat: Array<FloatArray>,
    qBuf: FloatArray,
    qOff: Int,
    posRev: FloatArray,
    posBase: Int,
    scores: FloatArray,
    curSize: Int,
) {
    // Copy L1-hot Toeplitz slice (<= 512 B) so every inner FMA loop indexes arrays at zero offset,
    // preserving HotSpot C2 SuperWord AVX2 vectorization.
    System.arraycopy(posRev, posBase, scores, 0, curSize)
    if (!HARDWARE_FMA) {
        attentionScoresAccumMulAdd(kMat, qBuf, qOff, scores, curSize)
        return
    }
    var i = 0
    while (i < WIDTH) {
        val q0 = qBuf[qOff + i]; val q1 = qBuf[qOff + i + 1]; val q2 = qBuf[qOff + i + 2]; val q3 = qBuf[qOff + i + 3]
        val q4 = qBuf[qOff + i + 4]; val q5 = qBuf[qOff + i + 5]; val q6 = qBuf[qOff + i + 6]; val q7 = qBuf[qOff + i + 7]
        val k0 = kMat[i]; val k1 = kMat[i + 1]; val k2 = kMat[i + 2]; val k3 = kMat[i + 3]
        val k4 = kMat[i + 4]; val k5 = kMat[i + 5]; val k6 = kMat[i + 6]; val k7 = kMat[i + 7]
        for (t in 0 until curSize) {
            var a = Math.fma(q0, k0[t], scores[t])
            var b = Math.fma(q2, k2[t], q1 * k1[t])
            a = Math.fma(q3, k3[t], a)
            b = Math.fma(q4, k4[t], b)
            a = Math.fma(q5, k5[t], a)
            b = Math.fma(q6, k6[t], b)
            a = Math.fma(q7, k7[t], a)
            scores[t] = a + b
        }
        i += 8
    }
}

internal fun attentionScoresU8Fma(
    kMat: Array<FloatArray>,
    qBuf: FloatArray,
    qOff: Int,
    posRow: FloatArray,
    scores: FloatArray,
    curSize: Int,
) {
    if (!HARDWARE_FMA) {
        System.arraycopy(posRow, 0, scores, 0, curSize)
        attentionScoresAccumMulAdd(kMat, qBuf, qOff, scores, curSize)
        return
    }
    // Peel i = 0..7 fusing posRow[t] directly (avoids arraycopy and 1 load of scores).
    run {
        val q0 = qBuf[qOff]; val q1 = qBuf[qOff + 1]; val q2 = qBuf[qOff + 2]; val q3 = qBuf[qOff + 3]
        val q4 = qBuf[qOff + 4]; val q5 = qBuf[qOff + 5]; val q6 = qBuf[qOff + 6]; val q7 = qBuf[qOff + 7]
        val k0 = kMat[0]; val k1 = kMat[1]; val k2 = kMat[2]; val k3 = kMat[3]
        val k4 = kMat[4]; val k5 = kMat[5]; val k6 = kMat[6]; val k7 = kMat[7]
        for (t in 0 until curSize) {
            var a = Math.fma(q0, k0[t], posRow[t])
            var b = Math.fma(q2, k2[t], q1 * k1[t])
            a = Math.fma(q3, k3[t], a)
            b = Math.fma(q4, k4[t], b)
            a = Math.fma(q5, k5[t], a)
            b = Math.fma(q6, k6[t], b)
            a = Math.fma(q7, k7[t], a)
            scores[t] = a + b
        }
    }
    var i = 8
    while (i < WIDTH) {
        val q0 = qBuf[qOff + i]; val q1 = qBuf[qOff + i + 1]; val q2 = qBuf[qOff + i + 2]; val q3 = qBuf[qOff + i + 3]
        val q4 = qBuf[qOff + i + 4]; val q5 = qBuf[qOff + i + 5]; val q6 = qBuf[qOff + i + 6]; val q7 = qBuf[qOff + i + 7]
        val k0 = kMat[i]; val k1 = kMat[i + 1]; val k2 = kMat[i + 2]; val k3 = kMat[i + 3]
        val k4 = kMat[i + 4]; val k5 = kMat[i + 5]; val k6 = kMat[i + 6]; val k7 = kMat[i + 7]
        for (t in 0 until curSize) {
            var a = Math.fma(q0, k0[t], scores[t])
            var b = Math.fma(q2, k2[t], q1 * k1[t])
            a = Math.fma(q3, k3[t], a)
            b = Math.fma(q4, k4[t], b)
            a = Math.fma(q5, k5[t], a)
            b = Math.fma(q6, k6[t], b)
            a = Math.fma(q7, k7[t], a)
            scores[t] = a + b
        }
        i += 8
    }
}

internal fun valueMixAdd128U8Fma(
    vals: Array<FloatArray>,
    weights: FloatArray,
    curSize: Int,
    out: FloatArray,
) {
    if (!HARDWARE_FMA) {
        valueMixAdd128MulAdd(vals, weights, curSize, out)
        return
    }
    var t = 0
    val limit8 = curSize - 7
    while (t < limit8) {
        val w0 = weights[t]; val w1 = weights[t + 1]; val w2 = weights[t + 2]; val w3 = weights[t + 3]
        val w4 = weights[t + 4]; val w5 = weights[t + 5]; val w6 = weights[t + 6]; val w7 = weights[t + 7]
        val v0 = vals[t]; val v1 = vals[t + 1]; val v2 = vals[t + 2]; val v3 = vals[t + 3]
        val v4 = vals[t + 4]; val v5 = vals[t + 5]; val v6 = vals[t + 6]; val v7 = vals[t + 7]
        for (i in 0 until WIDTH) {
            var a = Math.fma(w0, v0[i], out[i])
            var b = Math.fma(w2, v2[i], w1 * v1[i])
            a = Math.fma(w3, v3[i], a)
            b = Math.fma(w4, v4[i], b)
            a = Math.fma(w5, v5[i], a)
            b = Math.fma(w6, v6[i], b)
            a = Math.fma(w7, v7[i], a)
            out[i] = a + b
        }
        t += 8
    }
    val limit4 = curSize - 3
    while (t < limit4) {
        val w0 = weights[t]; val w1 = weights[t + 1]; val w2 = weights[t + 2]; val w3 = weights[t + 3]
        val v0 = vals[t]; val v1 = vals[t + 1]; val v2 = vals[t + 2]; val v3 = vals[t + 3]
        for (i in 0 until WIDTH) {
            val a = Math.fma(w0, v0[i], out[i])
            val b = Math.fma(w2, v2[i], w1 * v1[i])
            out[i] = Math.fma(w3, v3[i], a) + b
        }
        t += 4
    }
    if (t + 1 < curSize) {
        val w0 = weights[t]; val w1 = weights[t + 1]
        val v0 = vals[t]; val v1 = vals[t + 1]
        for (i in 0 until WIDTH) out[i] = Math.fma(w1, v1[i], Math.fma(w0, v0[i], out[i]))
        t += 2
    }
    if (t < curSize) {
        val w0 = weights[t]
        val v0 = vals[t]
        for (i in 0 until WIDTH) out[i] = Math.fma(w0, v0[i], out[i])
    }
}

internal fun matvec768U8Fma(mt: Array<FloatArray>, x: FloatArray, y: FloatArray) {
    if (!HARDWARE_FMA) {
        matvecMulAddU4(mt, x, y, QKV_OUT)
        return
    }
    run {
        val x0 = x[0]; val x1 = x[1]; val x2 = x[2]; val x3 = x[3]
        val x4 = x[4]; val x5 = x[5]; val x6 = x[6]; val x7 = x[7]
        val c0 = mt[0]; val c1 = mt[1]; val c2 = mt[2]; val c3 = mt[3]
        val c4 = mt[4]; val c5 = mt[5]; val c6 = mt[6]; val c7 = mt[7]
        for (r in 0 until QKV_OUT) {
            val a = Math.fma(x1, c1[r], x0 * c0[r])
            val b = Math.fma(x3, c3[r], x2 * c2[r])
            val d = Math.fma(x5, c5[r], x4 * c4[r])
            val e = Math.fma(x7, c7[r], x6 * c6[r])
            y[r] = (a + b) + (d + e)
        }
    }
    var c = 8
    while (c < WIDTH) {
        val x0 = x[c]; val x1 = x[c + 1]; val x2 = x[c + 2]; val x3 = x[c + 3]
        val x4 = x[c + 4]; val x5 = x[c + 5]; val x6 = x[c + 6]; val x7 = x[c + 7]
        val c0 = mt[c]; val c1 = mt[c + 1]; val c2 = mt[c + 2]; val c3 = mt[c + 3]
        val c4 = mt[c + 4]; val c5 = mt[c + 5]; val c6 = mt[c + 6]; val c7 = mt[c + 7]
        for (r in 0 until QKV_OUT) {
            var a = Math.fma(x0, c0[r], y[r])
            var b = Math.fma(x2, c2[r], x1 * c1[r])
            a = Math.fma(x3, c3[r], a)
            b = Math.fma(x4, c4[r], b)
            a = Math.fma(x5, c5[r], a)
            b = Math.fma(x6, c6[r], b)
            a = Math.fma(x7, c7[r], a)
            y[r] = a + b
        }
        c += 8
    }
}

/** Fused head matvec [output(384)+bias, ptrQ(128), ptrK(128)], peeling c=0..7 to avoid bias copy & zero-init. */
internal fun matvec640BiasU8Fma(mt: Array<FloatArray>, x: FloatArray, biasRow: FloatArray, y: FloatArray) {
    if (!HARDWARE_FMA) {
        matvec640BiasMulAddU4(mt, x, biasRow, y)
        return
    }
    run {
        val x0 = x[0]; val x1 = x[1]; val x2 = x[2]; val x3 = x[3]
        val x4 = x[4]; val x5 = x[5]; val x6 = x[6]; val x7 = x[7]
        val c0 = mt[0]; val c1 = mt[1]; val c2 = mt[2]; val c3 = mt[3]
        val c4 = mt[4]; val c5 = mt[5]; val c6 = mt[6]; val c7 = mt[7]
        for (r in 0 until VOCAB) {
            var a = Math.fma(x0, c0[r], biasRow[r])
            var b = Math.fma(x2, c2[r], x1 * c1[r])
            a = Math.fma(x3, c3[r], a)
            b = Math.fma(x4, c4[r], b)
            a = Math.fma(x5, c5[r], a)
            b = Math.fma(x6, c6[r], b)
            a = Math.fma(x7, c7[r], a)
            y[r] = a + b
        }
        for (r in VOCAB until HEAD_OUT) {
            val a = Math.fma(x1, c1[r], x0 * c0[r])
            val b = Math.fma(x3, c3[r], x2 * c2[r])
            val d = Math.fma(x5, c5[r], x4 * c4[r])
            val e = Math.fma(x7, c7[r], x6 * c6[r])
            y[r] = (a + b) + (d + e)
        }
    }
    var c = 8
    while (c < WIDTH) {
        val x0 = x[c]; val x1 = x[c + 1]; val x2 = x[c + 2]; val x3 = x[c + 3]
        val x4 = x[c + 4]; val x5 = x[c + 5]; val x6 = x[c + 6]; val x7 = x[c + 7]
        val c0 = mt[c]; val c1 = mt[c + 1]; val c2 = mt[c + 2]; val c3 = mt[c + 3]
        val c4 = mt[c + 4]; val c5 = mt[c + 5]; val c6 = mt[c + 6]; val c7 = mt[c + 7]
        for (r in 0 until HEAD_OUT) {
            var a = Math.fma(x0, c0[r], y[r])
            var b = Math.fma(x2, c2[r], x1 * c1[r])
            a = Math.fma(x3, c3[r], a)
            b = Math.fma(x4, c4[r], b)
            a = Math.fma(x5, c5[r], a)
            b = Math.fma(x6, c6[r], b)
            a = Math.fma(x7, c7[r], a)
            y[r] = a + b
        }
        c += 8
    }
}

internal fun matvec128x128U8Fma(mt: Array<FloatArray>, x: FloatArray, y: FloatArray) {
    if (!HARDWARE_FMA) {
        matvecMulAddU4(mt, x, y, WIDTH)
        return
    }
    run {
        val x0 = x[0]; val x1 = x[1]; val x2 = x[2]; val x3 = x[3]
        val x4 = x[4]; val x5 = x[5]; val x6 = x[6]; val x7 = x[7]
        val c0 = mt[0]; val c1 = mt[1]; val c2 = mt[2]; val c3 = mt[3]
        val c4 = mt[4]; val c5 = mt[5]; val c6 = mt[6]; val c7 = mt[7]
        for (r in 0 until WIDTH) {
            val a = Math.fma(x1, c1[r], x0 * c0[r])
            val b = Math.fma(x3, c3[r], x2 * c2[r])
            val d = Math.fma(x5, c5[r], x4 * c4[r])
            val e = Math.fma(x7, c7[r], x6 * c6[r])
            y[r] = (a + b) + (d + e)
        }
    }
    var c = 8
    while (c < WIDTH) {
        val x0 = x[c]; val x1 = x[c + 1]; val x2 = x[c + 2]; val x3 = x[c + 3]
        val x4 = x[c + 4]; val x5 = x[c + 5]; val x6 = x[c + 6]; val x7 = x[c + 7]
        val c0 = mt[c]; val c1 = mt[c + 1]; val c2 = mt[c + 2]; val c3 = mt[c + 3]
        val c4 = mt[c + 4]; val c5 = mt[c + 5]; val c6 = mt[c + 6]; val c7 = mt[c + 7]
        for (r in 0 until WIDTH) {
            var a = Math.fma(x0, c0[r], y[r])
            var b = Math.fma(x2, c2[r], x1 * c1[r])
            a = Math.fma(x3, c3[r], a)
            b = Math.fma(x4, c4[r], b)
            a = Math.fma(x5, c5[r], a)
            b = Math.fma(x6, c6[r], b)
            a = Math.fma(x7, c7[r], a)
            y[r] = a + b
        }
        c += 8
    }
}

/** Exploits ~83% ReLU zero-sparsity by compacting positive entries and accumulating 8/4 columns with 2-chain FMA. */
internal fun matvecAddSparseRelu128(
    mt: Array<FloatArray>,
    hidden: FloatArray,
    y: FloatArray,
    nzIdx: IntArray,
    nzVal: FloatArray,
) {
    var count = 0
    for (c in 0 until WIDTH) {
        val hc = hidden[c]
        nzIdx[count] = c
        nzVal[count] = hc
        if (hc > 0f) count++
    }
    if (!HARDWARE_FMA) {
        matvecAddSparseRelu128MulAdd(mt, y, nzIdx, nzVal, count)
        return
    }
    var k = 0
    val limit8 = count - 7
    while (k < limit8) {
        val v0 = nzVal[k]; val v1 = nzVal[k + 1]; val v2 = nzVal[k + 2]; val v3 = nzVal[k + 3]
        val v4 = nzVal[k + 4]; val v5 = nzVal[k + 5]; val v6 = nzVal[k + 6]; val v7 = nzVal[k + 7]
        val c0 = mt[nzIdx[k]]; val c1 = mt[nzIdx[k + 1]]; val c2 = mt[nzIdx[k + 2]]; val c3 = mt[nzIdx[k + 3]]
        val c4 = mt[nzIdx[k + 4]]; val c5 = mt[nzIdx[k + 5]]; val c6 = mt[nzIdx[k + 6]]; val c7 = mt[nzIdx[k + 7]]
        for (r in 0 until WIDTH) {
            var a = Math.fma(v0, c0[r], y[r])
            var b = Math.fma(v2, c2[r], v1 * c1[r])
            a = Math.fma(v3, c3[r], a)
            b = Math.fma(v4, c4[r], b)
            a = Math.fma(v5, c5[r], a)
            b = Math.fma(v6, c6[r], b)
            a = Math.fma(v7, c7[r], a)
            y[r] = a + b
        }
        k += 8
    }
    val limit4 = count - 3
    while (k < limit4) {
        val v0 = nzVal[k]; val v1 = nzVal[k + 1]; val v2 = nzVal[k + 2]; val v3 = nzVal[k + 3]
        val c0 = mt[nzIdx[k]]; val c1 = mt[nzIdx[k + 1]]; val c2 = mt[nzIdx[k + 2]]; val c3 = mt[nzIdx[k + 3]]
        for (r in 0 until WIDTH) {
            val a = Math.fma(v0, c0[r], y[r])
            val b = Math.fma(v2, c2[r], v1 * c1[r])
            y[r] = Math.fma(v3, c3[r], a) + b
        }
        k += 4
    }
    while (k < count) {
        val v0 = nzVal[k]
        val c0 = mt[nzIdx[k]]
        for (r in 0 until WIDTH) y[r] = Math.fma(v0, c0[r], y[r])
        k++
    }
}

internal fun gemmB4U2Fma(
    wt: Array<FloatArray>,
    xBatch: Array<FloatArray>,
    yBatch: Array<FloatArray>,
    count: Int,
    cols: Int,
    rows: Int,
) {
    if (!HARDWARE_FMA) {
        gemmB4U2MulAdd(wt, xBatch, yBatch, count, cols, rows)
        return
    }
    var b = 0
    val limit4 = count - 3
    while (b < limit4) {
        val x0 = xBatch[b]; val x1 = xBatch[b + 1]; val x2 = xBatch[b + 2]; val x3 = xBatch[b + 3]
        val y0 = yBatch[b]; val y1 = yBatch[b + 1]; val y2 = yBatch[b + 2]; val y3 = yBatch[b + 3]
        run {
            val a0 = x0[0]; val a1 = x1[0]; val a2 = x2[0]; val a3 = x3[0]
            val b0 = x0[1]; val b1 = x1[1]; val b2 = x2[1]; val b3 = x3[1]
            val w0 = wt[0]; val w1 = wt[1]
            for (r in 0 until rows) {
                val u = w0[r]
                val v = w1[r]
                y0[r] = Math.fma(b0, v, a0 * u)
                y1[r] = Math.fma(b1, v, a1 * u)
                y2[r] = Math.fma(b2, v, a2 * u)
                y3[r] = Math.fma(b3, v, a3 * u)
            }
        }
        var c = 2
        while (c < cols) {
            val a0 = x0[c]; val a1 = x1[c]; val a2 = x2[c]; val a3 = x3[c]
            val b0 = x0[c + 1]; val b1 = x1[c + 1]; val b2 = x2[c + 1]; val b3 = x3[c + 1]
            val w0 = wt[c]; val w1 = wt[c + 1]
            for (r in 0 until rows) {
                val u = w0[r]
                val v = w1[r]
                y0[r] = Math.fma(b0, v, Math.fma(a0, u, y0[r]))
                y1[r] = Math.fma(b1, v, Math.fma(a1, u, y1[r]))
                y2[r] = Math.fma(b2, v, Math.fma(a2, u, y2[r]))
                y3[r] = Math.fma(b3, v, Math.fma(a3, u, y3[r]))
            }
            c += 2
        }
        b += 4
    }
    while (b < count) {
        gemmTailU4Fma(wt, xBatch[b], yBatch[b], cols, rows)
        b++
    }
}

internal fun gemmTailU4Fma(
    wt: Array<FloatArray>,
    xb: FloatArray,
    yb: FloatArray,
    cols: Int,
    rows: Int,
) {
    if (!HARDWARE_FMA) {
        gemmTailU4MulAdd(wt, xb, yb, cols, rows)
        return
    }
    for (r in 0 until rows) yb[r] = 0f
    var c = 0
    while (c < cols) {
        val x0 = xb[c]; val x1 = xb[c + 1]; val x2 = xb[c + 2]; val x3 = xb[c + 3]
        val c0 = wt[c]; val c1 = wt[c + 1]; val c2 = wt[c + 2]; val c3 = wt[c + 3]
        for (r in 0 until rows) {
            val a = Math.fma(x0, c0[r], yb[r])
            val b2 = Math.fma(x2, c2[r], x1 * c1[r])
            yb[r] = Math.fma(x3, c3[r], a) + b2
        }
        c += 4
    }
}

// --- Non-FMA SIMD fallbacks (used automatically when HARDWARE_FMA is false) ---

internal fun attentionScoresAccumMulAdd(
    kMat: Array<FloatArray>,
    qBuf: FloatArray,
    qOff: Int,
    scores: FloatArray,
    curSize: Int,
) {
    var i = 0
    while (i < WIDTH) {
        val q0 = qBuf[qOff + i]; val q1 = qBuf[qOff + i + 1]; val q2 = qBuf[qOff + i + 2]; val q3 = qBuf[qOff + i + 3]
        val k0 = kMat[i]; val k1 = kMat[i + 1]; val k2 = kMat[i + 2]; val k3 = kMat[i + 3]
        for (t in 0 until curSize) {
            scores[t] = (scores[t] + q0 * k0[t] + q1 * k1[t]) + (q2 * k2[t] + q3 * k3[t])
        }
        i += 4
    }
}

internal fun valueMixAdd128MulAdd(
    vals: Array<FloatArray>,
    weights: FloatArray,
    curSize: Int,
    out: FloatArray,
) {
    var t = 0
    val limit4 = curSize - 3
    while (t < limit4) {
        val w0 = weights[t]; val w1 = weights[t + 1]; val w2 = weights[t + 2]; val w3 = weights[t + 3]
        val v0 = vals[t]; val v1 = vals[t + 1]; val v2 = vals[t + 2]; val v3 = vals[t + 3]
        for (i in 0 until WIDTH) {
            out[i] = (out[i] + w0 * v0[i] + w1 * v1[i]) + (w2 * v2[i] + w3 * v3[i])
        }
        t += 4
    }
    while (t < curSize) {
        val w0 = weights[t]
        val v0 = vals[t]
        for (i in 0 until WIDTH) out[i] += w0 * v0[i]
        t++
    }
}

internal fun matvecMulAddU4(mt: Array<FloatArray>, x: FloatArray, y: FloatArray, rows: Int) {
    run {
        val x0 = x[0]; val x1 = x[1]; val x2 = x[2]; val x3 = x[3]
        val c0 = mt[0]; val c1 = mt[1]; val c2 = mt[2]; val c3 = mt[3]
        for (r in 0 until rows) y[r] = (x0 * c0[r] + x1 * c1[r]) + (x2 * c2[r] + x3 * c3[r])
    }
    var c = 4
    while (c < WIDTH) {
        val x0 = x[c]; val x1 = x[c + 1]; val x2 = x[c + 2]; val x3 = x[c + 3]
        val c0 = mt[c]; val c1 = mt[c + 1]; val c2 = mt[c + 2]; val c3 = mt[c + 3]
        for (r in 0 until rows) y[r] = (y[r] + x0 * c0[r] + x1 * c1[r]) + (x2 * c2[r] + x3 * c3[r])
        c += 4
    }
}

internal fun matvec640BiasMulAddU4(mt: Array<FloatArray>, x: FloatArray, biasRow: FloatArray, y: FloatArray) {
    run {
        val x0 = x[0]; val x1 = x[1]; val x2 = x[2]; val x3 = x[3]
        val c0 = mt[0]; val c1 = mt[1]; val c2 = mt[2]; val c3 = mt[3]
        for (r in 0 until VOCAB) y[r] = (biasRow[r] + x0 * c0[r] + x1 * c1[r]) + (x2 * c2[r] + x3 * c3[r])
        for (r in VOCAB until HEAD_OUT) y[r] = (x0 * c0[r] + x1 * c1[r]) + (x2 * c2[r] + x3 * c3[r])
    }
    var c = 4
    while (c < WIDTH) {
        val x0 = x[c]; val x1 = x[c + 1]; val x2 = x[c + 2]; val x3 = x[c + 3]
        val c0 = mt[c]; val c1 = mt[c + 1]; val c2 = mt[c + 2]; val c3 = mt[c + 3]
        for (r in 0 until HEAD_OUT) y[r] = (y[r] + x0 * c0[r] + x1 * c1[r]) + (x2 * c2[r] + x3 * c3[r])
        c += 4
    }
}

internal fun matvecAddSparseRelu128MulAdd(
    mt: Array<FloatArray>,
    y: FloatArray,
    nzIdx: IntArray,
    nzVal: FloatArray,
    count: Int,
) {
    var k = 0
    val limit4 = count - 3
    while (k < limit4) {
        val v0 = nzVal[k]; val v1 = nzVal[k + 1]; val v2 = nzVal[k + 2]; val v3 = nzVal[k + 3]
        val c0 = mt[nzIdx[k]]; val c1 = mt[nzIdx[k + 1]]; val c2 = mt[nzIdx[k + 2]]; val c3 = mt[nzIdx[k + 3]]
        for (r in 0 until WIDTH) y[r] = (y[r] + v0 * c0[r] + v1 * c1[r]) + (v2 * c2[r] + v3 * c3[r])
        k += 4
    }
    while (k < count) {
        val v0 = nzVal[k]
        val c0 = mt[nzIdx[k]]
        for (r in 0 until WIDTH) y[r] += v0 * c0[r]
        k++
    }
}

internal fun gemmB4U2MulAdd(
    wt: Array<FloatArray>,
    xBatch: Array<FloatArray>,
    yBatch: Array<FloatArray>,
    count: Int,
    cols: Int,
    rows: Int,
) {
    var b = 0
    val limit4 = count - 3
    while (b < limit4) {
        val x0 = xBatch[b]; val x1 = xBatch[b + 1]; val x2 = xBatch[b + 2]; val x3 = xBatch[b + 3]
        val y0 = yBatch[b]; val y1 = yBatch[b + 1]; val y2 = yBatch[b + 2]; val y3 = yBatch[b + 3]
        run {
            val a0 = x0[0]; val a1 = x1[0]; val a2 = x2[0]; val a3 = x3[0]
            val b0 = x0[1]; val b1 = x1[1]; val b2 = x2[1]; val b3 = x3[1]
            val w0 = wt[0]; val w1 = wt[1]
            for (r in 0 until rows) {
                val u = w0[r]
                val v = w1[r]
                y0[r] = a0 * u + b0 * v
                y1[r] = a1 * u + b1 * v
                y2[r] = a2 * u + b2 * v
                y3[r] = a3 * u + b3 * v
            }
        }
        var c = 2
        while (c < cols) {
            val a0 = x0[c]; val a1 = x1[c]; val a2 = x2[c]; val a3 = x3[c]
            val b0 = x0[c + 1]; val b1 = x1[c + 1]; val b2 = x2[c + 1]; val b3 = x3[c + 1]
            val w0 = wt[c]; val w1 = wt[c + 1]
            for (r in 0 until rows) {
                val u = w0[r]
                val v = w1[r]
                y0[r] = (y0[r] + a0 * u) + b0 * v
                y1[r] = (y1[r] + a1 * u) + b1 * v
                y2[r] = (y2[r] + a2 * u) + b2 * v
                y3[r] = (y3[r] + a3 * u) + b3 * v
            }
            c += 2
        }
        b += 4
    }
    while (b < count) {
        gemmTailU4MulAdd(wt, xBatch[b], yBatch[b], cols, rows)
        b++
    }
}

internal fun gemmTailU4MulAdd(
    wt: Array<FloatArray>,
    xb: FloatArray,
    yb: FloatArray,
    cols: Int,
    rows: Int,
) {
    for (r in 0 until rows) yb[r] = 0f
    var c = 0
    while (c < cols) {
        val x0 = xb[c]; val x1 = xb[c + 1]; val x2 = xb[c + 2]; val x3 = xb[c + 3]
        val c0 = wt[c]; val c1 = wt[c + 1]; val c2 = wt[c + 2]; val c3 = wt[c + 3]
        for (r in 0 until rows) {
            yb[r] = (yb[r] + x0 * c0[r] + x1 * c1[r]) + (x2 * c2[r] + x3 * c3[r])
        }
        c += 4
    }
}
