package daughter

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.StandardCharsets
import java.nio.file.Files
import java.nio.file.Path
import java.util.Arrays
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.atomic.AtomicInteger

/**
 * Pure-Kotlin inference engine for Mozilla Firefox Translations / Bergamot Tiny Transformer-SSRU models.
 *
 * Key optimizations (all mathematically equivalent to single-sentence greedy decoding):
 * - Keeps all Marian `intgemm8` weights natively as 2D `Array<ByteArray>` (`int8`) with per-tensor FP32
 *   dequantization scales so HotSpot C2 SuperWord auto-vectorizes `byte -> float` AVX2 FMA while
 *   shrinking weight memory 4x (~140 MB -> ~35 MB across both directions, fitting decoder in L3).
 * - Decodes up to 24 sentences simultaneously on a single core (`translateSentences`) in lockstep via
 *   `B4/B3/B2/B1` GEMM kernels, with per-sentence attention slices and a per-sentence shortlist
 *   candidate bitmask so outputs are identical to independent single-sentence decoding.
 * - Pre-caches the static top-frequency shortlist columns (`firstLimit`) per workspace and gathers
 *   only dynamic candidate columns in 4-wide tiles as raw bytes.
 * - Read-only after load and thread-safe via a bounded reusable workspace pool.
 */
internal class MarianModel private constructor(
    private val srcSpm: SentencePiece,
    private val trgSpm: SentencePiece,
    private val encEmbBytes: ByteArray,
    private val encEmbInputScale: Float, // sqrt(DIM) / quantMultB
    private val decEmbBytes: ByteArray,
    private val decEmbInvQ: Float, // 1 / quantMultB
    private val decEmbInputScale: Float, // sqrt(DIM) / quantMultB
    private val outBias: FloatArray, // [32000]
    private val encLayers: Array<EncoderLayer>,
    private val decLayers: Array<DecoderLayer>,
    private val lexFirstNum: Int,
    private val lexOffsets: IntArray, // [vocab + 1]
    private val lexIndices: IntArray,
    private val posEnc: Array<FloatArray>, // [MAX_PE][DIM]
) {
    private val vocabSize = outBias.size
    private val firstLimit = minOf(lexFirstNum, vocabSize)
    private val maxPooled = Runtime.getRuntime().availableProcessors().coerceIn(1, 4)
    private val pooledCount = AtomicInteger(0)
    private val pool = ConcurrentLinkedQueue<Workspace>()

    /** Translates a single sentence using greedy decoding (`beam-size: 1`). */
    fun translateSentence(sentence: String): String {
        val trimmed = sentence.trim()
        if (trimmed.isEmpty()) return ""
        val allIds = srcSpm.encode(trimmed)
        if (allIds.size <= 1) return ""

        // Match Bergamot `max-length-break: 128`: chunk very long sentences cleanly.
        val bodyLen = allIds.size - 1 // exclude trailing EOS
        if (bodyLen < MAX_SRC_LEN) {
            return translateTokenChunk(allIds, allIds.size)
        }
        val sb = StringBuilder()
        var offset = 0
        val chunk = IntArray(MAX_SRC_LEN)
        while (offset < bodyLen) {
            val take = minOf(MAX_SRC_LEN - 1, bodyLen - offset)
            System.arraycopy(allIds, offset, chunk, 0, take)
            chunk[take] = EOS_ID
            val piece = translateTokenChunk(chunk, take + 1)
            if (piece.isNotEmpty()) {
                if (sb.isNotEmpty()) sb.append(' ')
                sb.append(piece)
            }
            offset += take
        }
        return sb.toString()
    }

    /**
     * Translates a list of independent sentences, batching compatible sentences together on a single
     * core while producing outputs identical to calling [translateSentence] on each.
     */
    fun translateSentences(sentences: List<String>): Array<String> {
        val n = sentences.size
        val results = Array(n) { "" }
        if (n == 0) return results
        if (n == 1) {
            results[0] = translateSentence(sentences[0])
            return results
        }

        val encoded = arrayOfNulls<IntArray>(n)
        val batchable = IntArray(n)
        var batchableCount = 0

        for (i in 0 until n) {
            val trimmed = sentences[i].trim()
            if (trimmed.isEmpty()) continue
            val allIds = srcSpm.encode(trimmed)
            if (allIds.size <= 1) continue
            if (allIds.size <= MAX_SRC_LEN) {
                encoded[i] = allIds
                batchable[batchableCount++] = i
            } else {
                results[i] = translateSentence(trimmed)
            }
        }
        if (batchableCount == 0) return results

        // Insertion-sort batchable indices by source length so similarly sized sentences decode together.
        for (i in 1 until batchableCount) {
            val keyIdx = batchable[i]
            val keyLen = encoded[keyIdx]!!.size
            var j = i - 1
            while (j >= 0 && encoded[batchable[j]]!!.size > keyLen) {
                batchable[j + 1] = batchable[j]
                j--
            }
            batchable[j + 1] = keyIdx
        }

        val ws = borrowWorkspace()
        try {
            val bIds = arrayOfNulls<IntArray>(MAX_BATCH)
            val bOrig = IntArray(MAX_BATCH)
            var idx = 0
            while (idx < batchableCount) {
                var bCount = 0
                var totalTokens = 0
                while (idx < batchableCount && bCount < MAX_BATCH) {
                    val orig = batchable[idx]
                    val ids = encoded[orig]!!
                    if (bCount > 0 && totalTokens + ids.size > MAX_SRC_LEN) break
                    bOrig[bCount] = orig
                    bIds[bCount] = ids
                    totalTokens += ids.size
                    bCount++
                    idx++
                }
                if (bCount == 1) {
                    val ids = bIds[0]!!
                    results[bOrig[0]] = ws.runSingle(ids, ids.size)
                } else {
                    ws.runBatch(bIds, bCount, bOrig, results)
                }
            }
        } finally {
            returnWorkspace(ws)
        }
        return results
    }

    private fun translateTokenChunk(srcIds: IntArray, srcLen: Int): String {
        val ws = borrowWorkspace()
        try {
            return ws.runSingle(srcIds, srcLen)
        } finally {
            returnWorkspace(ws)
        }
    }

    private fun borrowWorkspace(): Workspace =
        pool.poll()?.also { pooledCount.decrementAndGet() } ?: Workspace()

    private fun returnWorkspace(ws: Workspace) {
        ws.clear()
        if (pooledCount.incrementAndGet() <= maxPooled) {
            pool.offer(ws)
        } else {
            pooledCount.decrementAndGet()
        }
    }

    private class EncoderLayer(
        val qkvW: Array<ByteArray>, // [384][1152]: [Wq, Wk, Wv]
        val qScale: Float,
        val kScale: Float,
        val vScale: Float,
        val qkvB: FloatArray, // [1152]: [bq*scale, bk, bv]
        val woW: Array<ByteArray>, // [384][384]
        val woScale: Float,
        val woB: FloatArray, // [384]
        val woLnScale: FloatArray, // [384]
        val woLnBias: FloatArray, // [384]
        val ffnW1: Array<ByteArray>, // [384][1536]
        val ffn1Scale: Float,
        val ffnB1: FloatArray, // [1536]
        val ffnW2: Array<ByteArray>, // [1536][384]
        val ffn2Scale: Float,
        val ffnB2: FloatArray, // [384]
        val ffnLnScale: FloatArray, // [384]
        val ffnLnBias: FloatArray, // [384]
    )

    private class DecoderLayer(
        val rnnWWf: Array<ByteArray>, // [384][768]: [W(384), Wf(384)]
        val rnnWScale: Float,
        val rnnWfScale: Float,
        val rnnBf: FloatArray, // [384]
        val rnnLnScale: FloatArray, // [384]
        val rnnLnBias: FloatArray, // [384]
        val ctxKvW: Array<ByteArray>, // [384][768]: [Wk(384), Wv(384)]
        val ctxKScale: Float,
        val ctxVScale: Float,
        val ctxKvB: FloatArray, // [768]
        val ctxWq: Array<ByteArray>, // [384][384]
        val ctxQScale: Float,
        val ctxBq: FloatArray, // [384] (pre-scaled by 1/sqrt(48))
        val ctxWo: Array<ByteArray>, // [384][384]
        val ctxOScale: Float,
        val ctxBo: FloatArray, // [384]
        val ctxLnScale: FloatArray, // [384]
        val ctxLnBias: FloatArray, // [384]
        val ffnW1: Array<ByteArray>, // [384][1536]
        val ffn1Scale: Float,
        val ffnB1: FloatArray, // [1536]
        val ffnW2: Array<ByteArray>, // [1536][384]
        val ffn2Scale: Float,
        val ffnB2: FloatArray, // [384]
        val ffnLnScale: FloatArray, // [384]
        val ffnLnBias: FloatArray, // [384]
    )

    private inner class Workspace {
        // Encoder buffers (shared for single-sentence or packed batch up to MAX_SRC_LEN total tokens)
        private val encX = Array(MAX_SRC_LEN) { FloatArray(DIM) }
        private val encScaled = Array(MAX_SRC_LEN) { FloatArray(DIM) }
        private val encQkv = Array(MAX_SRC_LEN) { FloatArray(3 * DIM) }
        private val encCtx = Array(MAX_SRC_LEN) { FloatArray(DIM) }
        private val encOut = Array(MAX_SRC_LEN) { FloatArray(DIM) }
        private val encFfn = Array(MAX_SRC_LEN) { FloatArray(FFN_DIM) }

        // Precomputed cross-attention K and V per decoder layer: [layer][pos][2 * DIM]
        private val crossKv = Array(DEC_DEPTH) { Array(MAX_SRC_LEN) { FloatArray(2 * DIM) } }

        // Batched decoder buffers (index 0 also serves single-sentence mode)
        private val states = Array(MAX_BATCH) { Array(DEC_DEPTH) { FloatArray(DIM) } }
        private val yBatch = Array(MAX_BATCH) { FloatArray(DIM) }
        private val yScaledBatch = Array(MAX_BATCH) { FloatArray(DIM) }
        private val rnnOutBatch = Array(MAX_BATCH) { FloatArray(2 * DIM) }
        private val decQBatch = Array(MAX_BATCH) { FloatArray(DIM) }
        private val decCtxBatch = Array(MAX_BATCH) { FloatArray(DIM) }
        private val decTmpBatch = Array(MAX_BATCH) { FloatArray(DIM) }
        private val decFfnBatch = Array(MAX_BATCH) { FloatArray(FFN_DIM) }
        private val outIdsBatch = Array(MAX_BATCH) { IntArray(MAX_DEC_LEN) }

        // Scratch for SSRU sigmoid, attention softmax, and sparse FFN2 compaction
        private val gateBuf = FloatArray(DIM)
        private val negAbsGate = FloatArray(DIM)
        private val expPow2 = IntArray(DIM)
        private val expPoly = FloatArray(DIM)
        private val expOut = FloatArray(DIM)
        private val scores = FloatArray(MAX_SRC_LEN)
        private val attnW = FloatArray(MAX_SRC_LEN)
        private val nzIdx = IntArray(FFN_DIM)
        private val nzV0 = FloatArray(FFN_DIM)
        private val nzV1 = FloatArray(FFN_DIM)
        private val nzV2 = FloatArray(FFN_DIM)
        private val nzV3 = FloatArray(FFN_DIM)

        // Batch metadata
        private val srcOffs = IntArray(MAX_BATCH)
        private val srcLens = IntArray(MAX_BATCH)
        private val maxStepArr = IntArray(MAX_BATCH)
        private val outLens = IntArray(MAX_BATCH)
        private val activeSlots = IntArray(MAX_BATCH)

        // Shortlist deduplication & native int8 gathered output projection [DIM][candCount].
        // Entries [0 until firstLimit] are static across all sentences and populated once!
        private val seenStamp = IntArray(vocabSize)
        private val seenPos = IntArray(vocabSize)
        private var stamp = 0
        private var candCap = maxOf(1024, firstLimit + 512)
        private var candIds = IntArray(candCap)
        private var candMask = IntArray(candCap)
        private var candBias = FloatArray(candCap)
        private var candLogitsBatch = Array(MAX_BATCH) { FloatArray(candCap) }
        private var candWT = Array(DIM) { ByteArray(candCap) }

        init {
            val decBytes = decEmbBytes
            for (v in 0 until firstLimit) {
                candIds[v] = v
                candBias[v] = outBias[v]
                candMask[v] = -1
            }
            gatherEmbBytes(decBytes, candIds, candWT, 0, firstLimit)
        }

        fun clear() {
            for (b in 0 until MAX_BATCH) {
                for (l in 0 until DEC_DEPTH) Arrays.fill(states[b][l], 0f)
                Arrays.fill(outIdsBatch[b], 0)
                Arrays.fill(yBatch[b], 0f)
                Arrays.fill(yScaledBatch[b], 0f)
                Arrays.fill(candLogitsBatch[b], 0f)
            }
            if (candCap > firstLimit) {
                Arrays.fill(candIds, firstLimit, candCap, 0)
                Arrays.fill(candMask, firstLimit, candCap, 0)
            }
        }

        private fun ensureCandCapacity(cap: Int) {
            if (candCap < cap) {
                val newCap = maxOf(cap, candCap * 2)
                candIds = candIds.copyOf(newCap)
                candMask = candMask.copyOf(newCap)
                candBias = candBias.copyOf(newCap)
                candLogitsBatch = Array(MAX_BATCH) { FloatArray(newCap) }
                candWT = Array(DIM) { d -> candWT[d].copyOf(newCap) }
                candCap = newCap
            }
        }

        fun runSingle(srcIds: IntArray, srcLen: Int): String {
            srcOffs[0] = 0
            srcLens[0] = srcLen
            encodePacked(srcIds, 0, srcLen)
            runEncoderLayers(1, srcLen)

            val candCount = buildSingleShortlist(srcIds, srcLen)
            val cIds = candIds
            val cBias = candBias
            val cWT = candWT
            for (k in firstLimit until candCount) cBias[k] = outBias[cIds[k]]
            gatherEmbBytes(decEmbBytes, cIds, cWT, firstLimit, candCount)

            val y = yBatch[0]
            val yScaled = yScaledBatch[0]
            val rnnOut = rnnOutBatch[0]
            val decQ = decQBatch[0]
            val decCtx = decCtxBatch[0]
            val decTmp = decTmpBatch[0]
            val decFfn = decFfnBatch[0]
            val candLogits = candLogitsBatch[0]
            val outIds = outIdsBatch[0]
            val stArr = states[0]

            for (l in 0 until DEC_DEPTH) Arrays.fill(stArr[l], 0f)
            val maxSteps = minOf(MAX_DEC_LEN, (srcLen * MAX_LEN_FACTOR).toInt() + 1)
            var outLen = 0
            val decBytes = decEmbBytes
            val decInScale = decEmbInputScale
            val decInvQ = decEmbInvQ

            for (step in 0 until maxSteps) {
                val pe = posEnc[step]
                if (step == 0) {
                    System.arraycopy(pe, 0, y, 0, DIM)
                } else {
                    val base = outIds[step - 1] * DIM
                    for (d in 0 until DIM) y[d] = Math.fma(decBytes[base + d].toFloat(), decInScale, pe[d])
                }

                for (l in 0 until DEC_DEPTH) {
                    val dl = decLayers[l]
                    marianMatvecI8U2(dl.rnnWWf, y, rnnOut, DIM, 2 * DIM)
                    applySsruStep(rnnOut, dl.rnnBf, dl.rnnWScale, dl.rnnWfScale, stArr[l], y)
                    layerNormInPlace(y, dl.rnnLnScale, dl.rnnLnBias)

                    scaleVec(y, yScaled, DIM, dl.ctxQScale)
                    marianMatvecBiasI8U2(dl.ctxWq, dl.ctxBq, yScaled, decQ, DIM, DIM)
                    crossAttention(crossKv[l], 0, srcLen, decQ, decCtx)

                    scaleVec(decCtx, yScaled, DIM, dl.ctxOScale)
                    marianMatvecBiasI8U2(dl.ctxWo, dl.ctxBo, yScaled, decTmp, DIM, DIM)
                    for (d in 0 until DIM) y[d] += decTmp[d]
                    layerNormInPlace(y, dl.ctxLnScale, dl.ctxLnBias)

                    scaleVec(y, yScaled, DIM, dl.ffn1Scale)
                    marianMatvecBiasI8U2(dl.ffnW1, dl.ffnB1, yScaled, decFfn, DIM, FFN_DIM)
                    System.arraycopy(dl.ffnB2, 0, decTmp, 0, DIM)
                    marianMatvecAddSparseReluI8(dl.ffnW2, decFfn, dl.ffn2Scale, decTmp, FFN_DIM, DIM, nzIdx, nzV0)
                    for (d in 0 until DIM) y[d] += decTmp[d]
                    layerNormInPlace(y, dl.ffnLnScale, dl.ffnLnBias)
                }

                scaleVec(y, yScaled, DIM, decInvQ)
                marianMatvecBiasI8U2(cWT, cBias, yScaled, candLogits, DIM, candCount)
                var bestIdx = 0
                var bestVal = candLogits[0]
                for (k in 1 until candCount) {
                    val v = candLogits[k]
                    if (v > bestVal) {
                        bestVal = v
                        bestIdx = k
                    }
                }
                val bestWord = cIds[bestIdx]
                if (bestWord == EOS_ID) break
                outIds[outLen++] = bestWord
            }
            return trgSpm.decode(outIds, outLen).trim()
        }

        fun runBatch(
            batchIds: Array<IntArray?>,
            batchCount: Int,
            origIndices: IntArray,
            results: Array<String>,
        ) {
            // 1. Pack source embeddings for all sentences in the batch (each with its own posEnc 0..len-1)
            var totalSrc = 0
            for (s in 0 until batchCount) {
                val ids = batchIds[s]!!
                val len = ids.size
                srcOffs[s] = totalSrc
                srcLens[s] = len
                encodePacked(ids, totalSrc, len)
                totalSrc += len
            }

            // 2. Run batched 6-layer Encoder + 4-layer cross-KV precomputation (isolated self-attention per sentence)
            runEncoderLayers(batchCount, totalSrc)

            // 3. Build union lexical shortlist with per-sentence 4-bit candidate mask
            val candCount = buildBatchShortlist(batchIds, batchCount)
            val cIds = candIds
            val cMask = candMask
            val cBias = candBias
            val cWT = candWT
            for (k in firstLimit until candCount) cBias[k] = outBias[cIds[k]]
            gatherEmbBytes(decEmbBytes, cIds, cWT, firstLimit, candCount)

            // 4. Lockstep batched greedy decoder across active sentences (B4 -> B3 -> B2 -> B1)
            var activeCount = batchCount
            var globalMaxSteps = 0
            for (s in 0 until batchCount) {
                for (l in 0 until DEC_DEPTH) Arrays.fill(states[s][l], 0f)
                outLens[s] = 0
                activeSlots[s] = s
                val ms = minOf(MAX_DEC_LEN, (srcLens[s] * MAX_LEN_FACTOR).toInt() + 1)
                maxStepArr[s] = ms
                if (ms > globalMaxSteps) globalMaxSteps = ms
            }

            val decBytes = decEmbBytes
            val decInScale = decEmbInputScale
            val decInvQ = decEmbInvQ

            for (step in 0 until globalMaxSteps) {
                if (activeCount == 0) break
                val pe = posEnc[step]
                for (a in 0 until activeCount) {
                    val orig = activeSlots[a]
                    val y = yBatch[a]
                    if (step == 0) {
                        System.arraycopy(pe, 0, y, 0, DIM)
                    } else {
                        val base = outIdsBatch[orig][step - 1] * DIM
                        for (d in 0 until DIM) y[d] = Math.fma(decBytes[base + d].toFloat(), decInScale, pe[d])
                    }
                }

                for (l in 0 until DEC_DEPTH) {
                    val dl = decLayers[l]
                    // 4a. SSRU
                    marianGemmI8(dl.rnnWWf, yBatch, rnnOutBatch, activeCount, DIM, 2 * DIM)
                    for (a in 0 until activeCount) {
                        val orig = activeSlots[a]
                        val y = yBatch[a]
                        applySsruStep(rnnOutBatch[a], dl.rnnBf, dl.rnnWScale, dl.rnnWfScale, states[orig][l], y)
                        layerNormInPlace(y, dl.rnnLnScale, dl.rnnLnBias)
                    }

                    // 4b. Cross-attention
                    scaleBatch(yBatch, yScaledBatch, activeCount, DIM, dl.ctxQScale)
                    marianGemmBiasI8(dl.ctxWq, dl.ctxBq, yScaledBatch, decQBatch, activeCount, DIM, DIM)
                    val ckv = crossKv[l]
                    for (a in 0 until activeCount) {
                        val orig = activeSlots[a]
                        crossAttention(ckv, srcOffs[orig], srcLens[orig], decQBatch[a], decCtxBatch[a])
                    }
                    scaleBatch(decCtxBatch, yScaledBatch, activeCount, DIM, dl.ctxOScale)
                    marianGemmBiasI8(dl.ctxWo, dl.ctxBo, yScaledBatch, decTmpBatch, activeCount, DIM, DIM)
                    for (a in 0 until activeCount) {
                        val y = yBatch[a]
                        val tmp = decTmpBatch[a]
                        for (d in 0 until DIM) y[d] += tmp[d]
                        layerNormInPlace(y, dl.ctxLnScale, dl.ctxLnBias)
                    }

                    // 4c. FFN: W1 -> batched sparse ReLU W2 -> residual + LayerNorm
                    scaleBatch(yBatch, yScaledBatch, activeCount, DIM, dl.ffn1Scale)
                    marianGemmBiasI8(dl.ffnW1, dl.ffnB1, yScaledBatch, decFfnBatch, activeCount, DIM, FFN_DIM)
                    marianBatchSparseReluI8(
                        dl.ffnW2, dl.ffnB2, decFfnBatch, dl.ffn2Scale, decTmpBatch, activeCount, FFN_DIM, DIM,
                        nzIdx, nzV0, nzV1, nzV2, nzV3,
                    )
                    for (a in 0 until activeCount) {
                        val y = yBatch[a]
                        val tmp = decTmpBatch[a]
                        for (d in 0 until DIM) y[d] += tmp[d]
                        layerNormInPlace(y, dl.ffnLnScale, dl.ffnLnBias)
                    }
                }

                // 4d. Batched shortlisted output logits + masked per-sentence argmax
                scaleBatch(yBatch, yScaledBatch, activeCount, DIM, decInvQ)
                marianGemmBiasI8(cWT, cBias, yScaledBatch, candLogitsBatch, activeCount, DIM, candCount)

                var nextActive = 0
                for (a in 0 until activeCount) {
                    val orig = activeSlots[a]
                    val bit = 1 shl orig
                    val logits = candLogitsBatch[a]
                    var bestIdx = 0
                    var bestVal = Float.NEGATIVE_INFINITY
                    // Static firstLimit tokens are valid for all sentences (no mask branch needed).
                    for (k in 0 until firstLimit) {
                        val v = logits[k]
                        if (v > bestVal) {
                            bestVal = v
                            bestIdx = k
                        }
                    }
                    for (k in firstLimit until candCount) {
                        if ((cMask[k] and bit) != 0) {
                            val v = logits[k]
                            if (v > bestVal) {
                                bestVal = v
                                bestIdx = k
                            }
                        }
                    }
                    val bestWord = cIds[bestIdx]
                    if (bestWord != EOS_ID) {
                        val pos = outLens[orig]
                        outIdsBatch[orig][pos] = bestWord
                        val newLen = pos + 1
                        outLens[orig] = newLen
                        if (newLen < maxStepArr[orig]) {
                            activeSlots[nextActive++] = orig
                        }
                    }
                }
                activeCount = nextActive
            }

            for (s in 0 until batchCount) {
                results[origIndices[s]] = trgSpm.decode(outIdsBatch[s], outLens[s]).trim()
            }
        }

        private fun encodePacked(srcIds: IntArray, dstOff: Int, len: Int) {
            val embBytes = encEmbBytes
            val embScale = encEmbInputScale
            for (t in 0 until len) {
                val id = srcIds[t].coerceIn(0, vocabSize - 1)
                val base = id * DIM
                val dst = encX[dstOff + t]
                val pe = posEnc[t]
                for (d in 0 until DIM) {
                    dst[d] = Math.fma(embBytes[base + d].toFloat(), embScale, pe[d])
                }
            }
        }

        private fun runEncoderLayers(sentCount: Int, totalSrc: Int) {
            for (l in 0 until ENC_DEPTH) {
                val layer = encLayers[l]
                marianGemmI8(layer.qkvW, encX, encQkv, totalSrc, DIM, 3 * DIM)
                val qSc = layer.qScale
                val kSc = layer.kScale
                val vSc = layer.vScale
                val qkvB = layer.qkvB
                for (t in 0 until totalSrc) {
                    val row = encQkv[t]
                    for (d in 0 until DIM) row[d] = Math.fma(row[d], qSc, qkvB[d])
                    for (d in DIM until 2 * DIM) row[d] = Math.fma(row[d], kSc, qkvB[d])
                    for (d in 2 * DIM until 3 * DIM) row[d] = Math.fma(row[d], vSc, qkvB[d])
                }

                // 8-head self-attention isolated to each sentence's own token slice
                for (sent in 0 until sentCount) {
                    val off = srcOffs[sent]
                    val len = srcLens[sent]
                    val end = off + len
                    for (t in off until end) {
                        val qRow = encQkv[t]
                        val cRow = encCtx[t]
                        for (h in 0 until HEADS) {
                            val hOff = h * HEAD_DIM
                            val kBase = DIM + hOff
                            val vBase = 2 * DIM + hOff

                            var max = Float.NEGATIVE_INFINITY
                            for (s in 0 until len) {
                                val kRow = encQkv[off + s]
                                var d0 = 0f; var d1 = 0f; var d2 = 0f; var d3 = 0f
                                var d = 0
                                while (d < HEAD_DIM) {
                                    d0 = Math.fma(qRow[hOff + d], kRow[kBase + d], d0)
                                    d1 = Math.fma(qRow[hOff + d + 1], kRow[kBase + d + 1], d1)
                                    d2 = Math.fma(qRow[hOff + d + 2], kRow[kBase + d + 2], d2)
                                    d3 = Math.fma(qRow[hOff + d + 3], kRow[kBase + d + 3], d3)
                                    d += 4
                                }
                                val dot = (d0 + d1) + (d2 + d3)
                                scores[s] = dot
                                if (dot > max) max = dot
                            }
                            marianSoftmax(scores, expPow2, expPoly, attnW, len, max)

                            for (d in 0 until HEAD_DIM) cRow[hOff + d] = 0f
                            for (s in 0 until len) {
                                val w = attnW[s]
                                val vRow = encQkv[off + s]
                                for (d in 0 until HEAD_DIM) {
                                    cRow[hOff + d] = Math.fma(w, vRow[vBase + d], cRow[hOff + d])
                                }
                            }
                        }
                    }
                }

                // Output projection + residual + post-LayerNorm
                scaleBatch(encCtx, encScaled, totalSrc, DIM, layer.woScale)
                marianGemmBiasI8(layer.woW, layer.woB, encScaled, encOut, totalSrc, DIM, DIM)
                for (t in 0 until totalSrc) {
                    val xRow = encX[t]
                    val oRow = encOut[t]
                    for (d in 0 until DIM) xRow[d] += oRow[d]
                    layerNormInPlace(xRow, layer.woLnScale, layer.woLnBias)
                }

                // FFN: W1 -> batched sparse ReLU W2 + residual + post-LayerNorm
                scaleBatch(encX, encScaled, totalSrc, DIM, layer.ffn1Scale)
                marianGemmBiasI8(layer.ffnW1, layer.ffnB1, encScaled, encFfn, totalSrc, DIM, FFN_DIM)
                marianBatchSparseReluI8(
                    layer.ffnW2, layer.ffnB2, encFfn, layer.ffn2Scale, encOut, totalSrc, FFN_DIM, DIM,
                    nzIdx, nzV0, nzV1, nzV2, nzV3,
                )
                for (t in 0 until totalSrc) {
                    val xRow = encX[t]
                    val oRow = encOut[t]
                    for (d in 0 until DIM) xRow[d] += oRow[d]
                    layerNormInPlace(xRow, layer.ffnLnScale, layer.ffnLnBias)
                }
            }

            // Precompute cross-attention K and V for all 4 decoder layers
            for (l in 0 until DEC_DEPTH) {
                val dl = decLayers[l]
                val ckv = crossKv[l]
                marianGemmI8(dl.ctxKvW, encX, ckv, totalSrc, DIM, 2 * DIM)
                val kSc = dl.ctxKScale
                val vSc = dl.ctxVScale
                val kvB = dl.ctxKvB
                for (t in 0 until totalSrc) {
                    val row = ckv[t]
                    for (d in 0 until DIM) row[d] = Math.fma(row[d], kSc, kvB[d])
                    for (d in DIM until 2 * DIM) row[d] = Math.fma(row[d], vSc, kvB[d])
                }
            }
        }

        private fun applySsruStep(
            rnnOut: FloatArray,
            bf: FloatArray,
            wSc: Float,
            wfSc: Float,
            st: FloatArray,
            y: FloatArray,
        ) {
            for (d in 0 until DIM) {
                val g = Math.fma(rnnOut[DIM + d], wfSc, bf[d])
                gateBuf[d] = g
                negAbsGate[d] = -Math.abs(g)
            }
            expVecF32Split(negAbsGate, expPow2, expPoly, expOut, DIM, 0.0f, 1.0f)
            for (d in 0 until DIM) {
                val e = expOut[d]
                val inv = 1.0f / (1.0f + e)
                val fg = if (gateBuf[d] >= 0f) inv else e * inv
                val c = Math.fma(fg, st[d], (1.0f - fg) * (rnnOut[d] * wSc))
                st[d] = c
                if (c > 0f) y[d] += c
            }
        }

        private fun crossAttention(
            ckv: Array<FloatArray>,
            off: Int,
            len: Int,
            decQ: FloatArray,
            decCtx: FloatArray,
        ) {
            for (h in 0 until HEADS) {
                val hOff = h * HEAD_DIM
                val vBase = DIM + hOff
                var max = Float.NEGATIVE_INFINITY
                for (s in 0 until len) {
                    val kvRow = ckv[off + s]
                    var d0 = 0f; var d1 = 0f; var d2 = 0f; var d3 = 0f
                    var d = 0
                    while (d < HEAD_DIM) {
                        d0 = Math.fma(decQ[hOff + d], kvRow[hOff + d], d0)
                        d1 = Math.fma(decQ[hOff + d + 1], kvRow[hOff + d + 1], d1)
                        d2 = Math.fma(decQ[hOff + d + 2], kvRow[hOff + d + 2], d2)
                        d3 = Math.fma(decQ[hOff + d + 3], kvRow[hOff + d + 3], d3)
                        d += 4
                    }
                    val dot = (d0 + d1) + (d2 + d3)
                    scores[s] = dot
                    if (dot > max) max = dot
                }
                marianSoftmax(scores, expPow2, expPoly, attnW, len, max)

                for (d in 0 until HEAD_DIM) decCtx[hOff + d] = 0f
                for (s in 0 until len) {
                    val w = attnW[s]
                    val kvRow = ckv[off + s]
                    for (d in 0 until HEAD_DIM) {
                        decCtx[hOff + d] = Math.fma(w, kvRow[vBase + d], decCtx[hOff + d])
                    }
                }
            }
        }

        private fun nextStamp(): Int {
            val cur = ++stamp
            if (cur == Int.MAX_VALUE) {
                Arrays.fill(seenStamp, 0)
                stamp = 1
                return 1
            }
            return cur
        }

        private fun buildSingleShortlist(srcIds: IntArray, srcLen: Int): Int {
            val curStamp = nextStamp()
            var count = firstLimit
            ensureCandCapacity(firstLimit + srcLen * 64)
            val maxSrc = lexOffsets.size - 1
            for (t in 0 until srcLen) {
                val sid = srcIds[t]
                if (sid in 0 until maxSrc) {
                    val start = lexOffsets[sid]
                    val end = lexOffsets[sid + 1]
                    if (count + (end - start) > candCap) ensureCandCapacity(count + (end - start))
                    for (p in start until end) {
                        val tid = lexIndices[p]
                        if (tid in firstLimit until vocabSize && seenStamp[tid] != curStamp) {
                            seenStamp[tid] = curStamp
                            candIds[count++] = tid
                        }
                    }
                }
            }
            return count
        }

        private fun buildBatchShortlist(batchIds: Array<IntArray?>, batchCount: Int): Int {
            val curStamp = nextStamp()
            var count = firstLimit
            val maxSrc = lexOffsets.size - 1
            for (s in 0 until batchCount) {
                val ids = batchIds[s]!!
                val bit = 1 shl s
                for (t in ids.indices) {
                    val sid = ids[t]
                    if (sid in 0 until maxSrc) {
                        val start = lexOffsets[sid]
                        val end = lexOffsets[sid + 1]
                        if (count + (end - start) > candCap) ensureCandCapacity(count + (end - start))
                        for (p in start until end) {
                            val tid = lexIndices[p]
                            if (tid in firstLimit until vocabSize) {
                                if (seenStamp[tid] != curStamp) {
                                    seenStamp[tid] = curStamp
                                    seenPos[tid] = count
                                    candIds[count] = tid
                                    candMask[count] = bit
                                    count++
                                } else {
                                    val pos = seenPos[tid]
                                    candMask[pos] = candMask[pos] or bit
                                }
                            }
                        }
                    }
                }
            }
            return count
        }
    }

    companion object {
        private const val ENC_DEPTH = 6
        private const val DEC_DEPTH = 4
        private const val DIM = 384
        private const val HEADS = 8
        private const val HEAD_DIM = DIM / HEADS // 48
        private const val FFN_DIM = 1536
        private const val EOS_ID = 0
        private const val MAX_BATCH = 24
        private const val MAX_SRC_LEN = 128
        private const val MAX_DEC_LEN = 320
        private const val MAX_PE = 512
        private const val MAX_LEN_FACTOR = 2.5
        private const val INV_SQRT_HEAD_DIM = 0.14433756729740643 // 1.0 / sqrt(48.0)

        private const val TYPE_FLOAT32 = 0x0404L
        private const val TYPE_INTGEMM8 = 0x4101L
        private const val LEX_MAGIC = -1073465481489016843L // 0xF118B4D501341775uL
        private const val MAX_MODEL_BYTES = 128L * 1024L * 1024L
        private const val MAX_LEX_BYTES = 32L * 1024L * 1024L

        fun load(dir: Path): MarianModel {
            val srcSpm = SentencePiece.load(dir.resolve("srcvocab"))
            val trgSpm = SentencePiece.load(dir.resolve("trgvocab"))
            val (firstNum, lexOffsets, lexIndices) = loadLex(dir.resolve("lex"))

            val modelPath = dir.resolve("model")
            val fileSize = Files.size(modelPath)
            require(fileSize in 64..MAX_MODEL_BYTES) { "Invalid Marian model size: $fileSize" }
            val raw = Files.readAllBytes(modelPath)
            val bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)

            val version = bb.long
            val numHeaders = bb.long
            require(version == 1L && numHeaders in 1..2048) {
                "Unsupported Marian binary header: version=$version headers=$numHeaders"
            }
            val n = numHeaders.toInt()
            val nameLens = LongArray(n)
            val types = LongArray(n)
            val shapeLens = LongArray(n)
            val dataLens = LongArray(n)
            for (i in 0 until n) {
                nameLens[i] = bb.long
                types[i] = bb.long
                shapeLens[i] = bb.long
                dataLens[i] = bb.long
            }
            val names = Array(n) { i ->
                val nl = nameLens[i].toInt()
                require(nl in 1..1024 && bb.position() + nl <= raw.size) { "Corrupt tensor name length" }
                val start = bb.position()
                bb.position(start + nl)
                var end = start + nl
                while (end > start && raw[end - 1].toInt() == 0) end--
                String(raw, start, end - start, StandardCharsets.UTF_8)
            }
            val shapes = Array(n) { i ->
                val sl = shapeLens[i].toInt()
                require(sl in 1..8 && bb.position() + sl * 4 <= raw.size) { "Corrupt tensor shape length" }
                IntArray(sl) { bb.int }
            }

            // Align to 256-byte boundary before tensor payloads
            var pos = (bb.position() + 255) and 255.inv()
            class TensorRef(val type: Long, val shape: IntArray, val offset: Int, val byteLen: Int)
            val map = HashMap<String, TensorRef>(n * 2)
            for (i in 0 until n) {
                val dl = dataLens[i]
                require(dl >= 0 && pos + dl <= raw.size.toLong()) { "Truncated tensor data for ${names[i]}" }
                map[names[i]] = TensorRef(types[i], shapes[i], pos, dl.toInt())
                pos = ((pos + dl.toInt()) + 255) and 255.inv()
            }

            fun reqRef(name: String): TensorRef =
                checkNotNull(map[name]) { "Missing tensor: $name" }

            fun readF32(name: String, expectedLen: Int): FloatArray {
                val ref = reqRef(name)
                require(ref.type == TYPE_FLOAT32) { "Expected float32 for $name" }
                require(ref.byteLen >= expectedLen * 4) { "Short float32 tensor $name" }
                val arr = FloatArray(expectedLen)
                ByteBuffer.wrap(raw, ref.offset, expectedLen * 4)
                    .order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(arr)
                return arr
            }

            fun readIntGemmRaw(name: String, rows: Int, cols: Int): Pair<ByteArray, Float> {
                val ref = reqRef(name)
                require(ref.type == TYPE_INTGEMM8) { "Expected intgemm8 for $name" }
                val numel = rows * cols
                require(ref.byteLen >= numel + 4) { "Short intgemm8 tensor $name" }
                val bytes = raw.copyOfRange(ref.offset, ref.offset + numel)
                val qMult = ByteBuffer.wrap(raw, ref.offset + numel, 4)
                    .order(ByteOrder.LITTLE_ENDIAN).float
                require(qMult.isFinite() && qMult > 0f) { "Invalid quantMult for $name: $qMult" }
                return bytes to qMult
            }

            fun readIntGemm2DByte(name: String, rows: Int, cols: Int, extraScale: Double = 1.0): Pair<Array<ByteArray>, Float> {
                val ref = reqRef(name)
                require(ref.type == TYPE_INTGEMM8) { "Expected intgemm8 for $name" }
                val numel = rows * cols
                require(ref.byteLen >= numel + 4) { "Short intgemm8 tensor $name" }
                val qMult = ByteBuffer.wrap(raw, ref.offset + numel, 4)
                    .order(ByteOrder.LITTLE_ENDIAN).float
                require(qMult.isFinite() && qMult > 0f) { "Invalid quantMult for $name: $qMult" }
                val scale = (extraScale / qMult.toDouble()).toFloat()
                val base = ref.offset
                val out = Array(rows) { ByteArray(cols) }
                var c0 = 0
                while (c0 < cols) {
                    val cEnd = minOf(c0 + 16, cols)
                    var r0 = 0
                    while (r0 < rows) {
                        val rEnd = minOf(r0 + 16, rows)
                        for (c in c0 until cEnd) {
                            val cOff = base + c * rows
                            for (r in r0 until rEnd) out[r][c] = raw[cOff + r]
                        }
                        r0 += 16
                    }
                    c0 += 16
                }
                return out to scale
            }

            fun fuseHorizontalByte(
                namesAndScales: List<Pair<String, Double>>,
                rows: Int,
                eachCols: Int,
            ): Pair<Array<ByteArray>, FloatArray> {
                val totalCols = namesAndScales.size * eachCols
                val out = Array(rows) { ByteArray(totalCols) }
                val scales = FloatArray(namesAndScales.size)
                for (idx in namesAndScales.indices) {
                    val (tName, extraScale) = namesAndScales[idx]
                    val ref = reqRef(tName)
                    require(ref.type == TYPE_INTGEMM8) { "Expected intgemm8 for $tName" }
                    val numel = rows * eachCols
                    require(ref.byteLen >= numel + 4) { "Short intgemm8 tensor $tName" }
                    val qMult = ByteBuffer.wrap(raw, ref.offset + numel, 4)
                        .order(ByteOrder.LITTLE_ENDIAN).float
                    require(qMult.isFinite() && qMult > 0f) { "Invalid quantMult for $tName: $qMult" }
                    scales[idx] = (extraScale / qMult.toDouble()).toFloat()
                    val base = ref.offset
                    val colOff = idx * eachCols
                    var c0 = 0
                    while (c0 < eachCols) {
                        val cEnd = minOf(c0 + 16, eachCols)
                        var r0 = 0
                        while (r0 < rows) {
                            val rEnd = minOf(r0 + 16, rows)
                            for (c in c0 until cEnd) {
                                val cOff = base + c * rows
                                val dstC = colOff + c
                                for (r in r0 until rEnd) out[r][dstC] = raw[cOff + r]
                            }
                            r0 += 16
                        }
                        c0 += 16
                    }
                }
                return out to scales
            }

            val sqrtDim = Math.sqrt(DIM.toDouble())
            val encEmbRef = reqRef("encoder_Wemb")
            val vocabSize = encEmbRef.shape[0]
            require(encEmbRef.shape[1] == DIM) { "Unexpected embedding dim: ${encEmbRef.shape[1]}" }
            val (encEmbBytes, encQ) = readIntGemmRaw("encoder_Wemb", vocabSize, DIM)
            val (decEmbBytes, decQ) = readIntGemmRaw("decoder_Wemb", vocabSize, DIM)
            val outBias = readF32("decoder_ff_logit_out_b", vocabSize)

            val encLayers = Array(ENC_DEPTH) { idx ->
                val p = "encoder_l${idx + 1}"
                val (qkvW, qkvScales) = fuseHorizontalByte(
                    listOf(
                        "${p}_self_Wq" to INV_SQRT_HEAD_DIM,
                        "${p}_self_Wk" to 1.0,
                        "${p}_self_Wv" to 1.0,
                    ),
                    DIM, DIM,
                )
                val bq = readF32("${p}_self_bq", DIM)
                val bk = readF32("${p}_self_bk", DIM)
                val bv = readF32("${p}_self_bv", DIM)
                val qkvB = FloatArray(3 * DIM)
                val scF = INV_SQRT_HEAD_DIM.toFloat()
                for (i in 0 until DIM) {
                    qkvB[i] = bq[i] * scF
                    qkvB[DIM + i] = bk[i]
                    qkvB[2 * DIM + i] = bv[i]
                }
                val (woW, woScale) = readIntGemm2DByte("${p}_self_Wo", DIM, DIM)
                val (ffnW1, ffn1Scale) = readIntGemm2DByte("${p}_ffn_W1", DIM, FFN_DIM)
                val (ffnW2, ffn2Scale) = readIntGemm2DByte("${p}_ffn_W2", FFN_DIM, DIM)
                EncoderLayer(
                    qkvW = qkvW,
                    qScale = qkvScales[0],
                    kScale = qkvScales[1],
                    vScale = qkvScales[2],
                    qkvB = qkvB,
                    woW = woW,
                    woScale = woScale,
                    woB = readF32("${p}_self_bo", DIM),
                    woLnScale = readF32("${p}_self_Wo_ln_scale", DIM),
                    woLnBias = readF32("${p}_self_Wo_ln_bias", DIM),
                    ffnW1 = ffnW1,
                    ffn1Scale = ffn1Scale,
                    ffnB1 = readF32("${p}_ffn_b1", FFN_DIM),
                    ffnW2 = ffnW2,
                    ffn2Scale = ffn2Scale,
                    ffnB2 = readF32("${p}_ffn_b2", DIM),
                    ffnLnScale = readF32("${p}_ffn_ffn_ln_scale", DIM),
                    ffnLnBias = readF32("${p}_ffn_ffn_ln_bias", DIM),
                )
            }

            val decLayers = Array(DEC_DEPTH) { idx ->
                val p = "decoder_l${idx + 1}"
                val (rnnWWf, rnnScales) = fuseHorizontalByte(
                    listOf("${p}_rnn_W" to 1.0, "${p}_rnn_Wf" to 1.0),
                    DIM, DIM,
                )
                val (ctxKvW, ctxKvScales) = fuseHorizontalByte(
                    listOf("${p}_context_Wk" to 1.0, "${p}_context_Wv" to 1.0),
                    DIM, DIM,
                )
                val ckB = readF32("${p}_context_bk", DIM)
                val cvB = readF32("${p}_context_bv", DIM)
                val ctxKvB = FloatArray(2 * DIM)
                System.arraycopy(ckB, 0, ctxKvB, 0, DIM)
                System.arraycopy(cvB, 0, ctxKvB, DIM, DIM)

                val cBq = readF32("${p}_context_bq", DIM)
                val scF = INV_SQRT_HEAD_DIM.toFloat()
                for (i in 0 until DIM) cBq[i] *= scF

                val (ctxWq, ctxQScale) = readIntGemm2DByte("${p}_context_Wq", DIM, DIM, INV_SQRT_HEAD_DIM)
                val (ctxWo, ctxOScale) = readIntGemm2DByte("${p}_context_Wo", DIM, DIM)
                val (ffnW1, ffn1Scale) = readIntGemm2DByte("${p}_ffn_W1", DIM, FFN_DIM)
                val (ffnW2, ffn2Scale) = readIntGemm2DByte("${p}_ffn_W2", FFN_DIM, DIM)

                DecoderLayer(
                    rnnWWf = rnnWWf,
                    rnnWScale = rnnScales[0],
                    rnnWfScale = rnnScales[1],
                    rnnBf = readF32("${p}_rnn_bf", DIM),
                    rnnLnScale = readF32("${p}_rnn_ffn_ln_scale", DIM),
                    rnnLnBias = readF32("${p}_rnn_ffn_ln_bias", DIM),
                    ctxKvW = ctxKvW,
                    ctxKScale = ctxKvScales[0],
                    ctxVScale = ctxKvScales[1],
                    ctxKvB = ctxKvB,
                    ctxWq = ctxWq,
                    ctxQScale = ctxQScale,
                    ctxBq = cBq,
                    ctxWo = ctxWo,
                    ctxOScale = ctxOScale,
                    ctxBo = readF32("${p}_context_bo", DIM),
                    ctxLnScale = readF32("${p}_context_Wo_ln_scale", DIM),
                    ctxLnBias = readF32("${p}_context_Wo_ln_bias", DIM),
                    ffnW1 = ffnW1,
                    ffn1Scale = ffn1Scale,
                    ffnB1 = readF32("${p}_ffn_b1", FFN_DIM),
                    ffnW2 = ffnW2,
                    ffn2Scale = ffn2Scale,
                    ffnB2 = readF32("${p}_ffn_b2", DIM),
                    ffnLnScale = readF32("${p}_ffn_ffn_ln_scale", DIM),
                    ffnLnBias = readF32("${p}_ffn_ffn_ln_bias", DIM),
                )
            }

            // Sinusoidal positional encodings (Marian layout: first half sin, second half cos).
            val half = DIM / 2
            val logInc = Math.log(10000.0) / (half - 1)
            val invTs = DoubleArray(half) { Math.exp(-it * logInc) }
            val posEnc = Array(MAX_PE) { posIdx ->
                FloatArray(DIM) { d ->
                    if (d < half) Math.sin(posIdx * invTs[d]).toFloat()
                    else Math.cos(posIdx * invTs[d - half]).toFloat()
                }
            }

            return MarianModel(
                srcSpm = srcSpm,
                trgSpm = trgSpm,
                encEmbBytes = encEmbBytes,
                encEmbInputScale = (sqrtDim / encQ.toDouble()).toFloat(),
                decEmbBytes = decEmbBytes,
                decEmbInvQ = (1.0 / decQ.toDouble()).toFloat(),
                decEmbInputScale = (sqrtDim / decQ.toDouble()).toFloat(),
                outBias = outBias,
                encLayers = encLayers,
                decLayers = decLayers,
                lexFirstNum = firstNum,
                lexOffsets = lexOffsets,
                lexIndices = lexIndices,
                posEnc = posEnc,
            )
        }

        private fun loadLex(path: Path): Triple<Int, IntArray, IntArray> {
            val size = Files.size(path)
            require(size in 48..MAX_LEX_BYTES) { "Invalid lexical shortlist size: $size" }
            val raw = Files.readAllBytes(path)
            val bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
            val magic = bb.long
            require(magic == LEX_MAGIC) { "Unexpected lexical shortlist magic" }
            bb.long // checksum
            val firstNum = bb.long
            bb.long // bestNum
            val wordToOffsetSize = bb.long
            val wordIndicesSize = bb.long
            require(
                firstNum in 0..10000 &&
                    wordToOffsetSize in 1..200000 &&
                    wordIndicesSize in 0..10_000_000 &&
                    48L + wordToOffsetSize * 8L + wordIndicesSize * 4L == size,
            ) { "Corrupt lexical shortlist header" }

            val offsets = IntArray(wordToOffsetSize.toInt()) {
                val off = bb.long
                require(off in 0..wordIndicesSize) { "Invalid shortlist offset: $off" }
                off.toInt()
            }
            val indices = IntArray(wordIndicesSize.toInt()) { bb.int }
            return Triple(firstNum.toInt(), offsets, indices)
        }
    }
}

internal fun scaleVec(src: FloatArray, dst: FloatArray, len: Int, scale: Float) {
    for (i in 0 until len) dst[i] = src[i] * scale
}

internal fun scaleBatch(src: Array<FloatArray>, dst: Array<FloatArray>, count: Int, len: Int, scale: Float) {
    for (b in 0 until count) {
        val s = src[b]
        val d = dst[b]
        for (i in 0 until len) d[i] = s[i] * scale
    }
}

internal fun gatherEmbBytes(
    decBytes: ByteArray,
    candIds: IntArray,
    candWT: Array<ByteArray>,
    from: Int,
    to: Int,
) {
    val dim = candWT.size
    var k = from
    val limit4 = to - 3
    while (k < limit4) {
        val b0 = candIds[k] * dim
        val b1 = candIds[k + 1] * dim
        val b2 = candIds[k + 2] * dim
        val b3 = candIds[k + 3] * dim
        for (d in 0 until dim) {
            val row = candWT[d]
            row[k] = decBytes[b0 + d]
            row[k + 1] = decBytes[b1 + d]
            row[k + 2] = decBytes[b2 + d]
            row[k + 3] = decBytes[b3 + d]
        }
        k += 4
    }
    while (k < to) {
        val b0 = candIds[k] * dim
        for (d in 0 until dim) candWT[d][k] = decBytes[b0 + d]
        k++
    }
}

internal fun marianSoftmax(
    scores: FloatArray,
    expPow2: IntArray,
    expPoly: FloatArray,
    attnW: FloatArray,
    len: Int,
    max: Float,
) {
    if (len >= 8) {
        expVecF32Split(scores, expPow2, expPoly, attnW, len, max, 1.0f)
        var sum = 0.0
        for (s in 0 until len) sum += attnW[s].toDouble()
        val invSum = (1.0 / sum).toFloat()
        for (s in 0 until len) attnW[s] *= invSum
    } else {
        var sum = 0.0
        val maxD = max.toDouble()
        for (s in 0 until len) {
            val e = fastExpNeg(scores[s].toDouble() - maxD)
            attnW[s] = e.toFloat()
            sum += e
        }
        val invSum = (1.0 / sum).toFloat()
        for (s in 0 until len) attnW[s] *= invSum
    }
}

internal fun layerNormInPlace(x: FloatArray, scale: FloatArray, bias: FloatArray) {
    val n = x.size
    var sum = 0.0
    for (i in 0 until n) sum += x[i].toDouble()
    val mean = sum / n
    var sq = 0.0
    for (i in 0 until n) {
        val d = x[i].toDouble() - mean
        sq += d * d
    }
    val invStd = (1.0 / Math.sqrt(sq / n + 1e-5)).toFloat()
    val meanF = mean.toFloat()
    for (i in 0 until n) {
        x[i] = Math.fma((x[i] - meanF) * invStd, scale[i], bias[i])
    }
}

// --- Small, C2-friendly native int8->fp32 matvec & GEMM kernels ---

internal fun marianMatvecI8U2(wt: Array<ByteArray>, x: FloatArray, y: FloatArray, cols: Int, rows: Int) {
    run {
        val x0 = x[0]; val x1 = x[1]
        val c0 = wt[0]; val c1 = wt[1]
        for (r in 0 until rows) y[r] = Math.fma(x1, c1[r].toFloat(), x0 * c0[r].toFloat())
    }
    var c = 2
    while (c < cols) {
        val x0 = x[c]; val x1 = x[c + 1]
        val c0 = wt[c]; val c1 = wt[c + 1]
        for (r in 0 until rows) y[r] = Math.fma(x1, c1[r].toFloat(), Math.fma(x0, c0[r].toFloat(), y[r]))
        c += 2
    }
}

internal fun marianMatvecBiasI8U2(
    wt: Array<ByteArray>,
    bias: FloatArray,
    x: FloatArray,
    y: FloatArray,
    cols: Int,
    rows: Int,
) {
    run {
        val x0 = x[0]; val x1 = x[1]
        val c0 = wt[0]; val c1 = wt[1]
        for (r in 0 until rows) y[r] = Math.fma(x1, c1[r].toFloat(), Math.fma(x0, c0[r].toFloat(), bias[r]))
    }
    var c = 2
    while (c < cols) {
        val x0 = x[c]; val x1 = x[c + 1]
        val c0 = wt[c]; val c1 = wt[c + 1]
        for (r in 0 until rows) y[r] = Math.fma(x1, c1[r].toFloat(), Math.fma(x0, c0[r].toFloat(), y[r]))
        c += 2
    }
}

internal fun marianMatvecAddSparseReluI8(
    wt: Array<ByteArray>,
    hidden: FloatArray,
    scale: Float,
    y: FloatArray,
    cols: Int,
    rows: Int,
    nzIdx: IntArray,
    nzVal: FloatArray,
) {
    var count = 0
    for (c in 0 until cols) {
        val hc = hidden[c]
        if (hc > 0f) {
            nzIdx[count] = c
            nzVal[count] = hc * scale
            count++
        }
    }
    var k = 0
    val limit2 = count - 1
    while (k < limit2) {
        val v0 = nzVal[k]; val v1 = nzVal[k + 1]
        val c0 = wt[nzIdx[k]]; val c1 = wt[nzIdx[k + 1]]
        for (r in 0 until rows) y[r] = Math.fma(v1, c1[r].toFloat(), Math.fma(v0, c0[r].toFloat(), y[r]))
        k += 2
    }
    if (k < count) {
        val v0 = nzVal[k]
        val c0 = wt[nzIdx[k]]
        for (r in 0 until rows) y[r] = Math.fma(v0, c0[r].toFloat(), y[r])
    }
}

/** Batched sparse ReLU FFN2 (`y[b] = bias + ReLU(hidden[b]) * scale * wt`), reading each active column once per 4 tokens. */
internal fun marianBatchSparseReluI8(
    wt: Array<ByteArray>,
    bias: FloatArray,
    hBatch: Array<FloatArray>,
    scale: Float,
    yBatch: Array<FloatArray>,
    count: Int,
    cols: Int,
    rows: Int,
    nzIdx: IntArray,
    nzV0: FloatArray,
    nzV1: FloatArray,
    nzV2: FloatArray,
    nzV3: FloatArray,
) {
    var b = 0
    val limit4 = count - 3
    while (b < limit4) {
        marianSparseReluI8B4(
            wt, bias, hBatch[b], hBatch[b + 1], hBatch[b + 2], hBatch[b + 3], scale,
            yBatch[b], yBatch[b + 1], yBatch[b + 2], yBatch[b + 3], cols, rows, nzIdx, nzV0, nzV1, nzV2, nzV3,
        )
        b += 4
    }
    when (count - b) {
        3 -> marianSparseReluI8B3(
            wt, bias, hBatch[b], hBatch[b + 1], hBatch[b + 2], scale,
            yBatch[b], yBatch[b + 1], yBatch[b + 2], cols, rows, nzIdx, nzV0, nzV1, nzV2,
        )
        2 -> marianSparseReluI8B2(
            wt, bias, hBatch[b], hBatch[b + 1], scale,
            yBatch[b], yBatch[b + 1], cols, rows, nzIdx, nzV0, nzV1,
        )
        1 -> {
            val yb = yBatch[b]
            System.arraycopy(bias, 0, yb, 0, rows)
            marianMatvecAddSparseReluI8(wt, hBatch[b], scale, yb, cols, rows, nzIdx, nzV0)
        }
    }
}

internal fun marianSparseReluI8B4(
    wt: Array<ByteArray>,
    bias: FloatArray,
    h0: FloatArray, h1: FloatArray, h2: FloatArray, h3: FloatArray,
    scale: Float,
    y0: FloatArray, y1: FloatArray, y2: FloatArray, y3: FloatArray,
    cols: Int,
    rows: Int,
    nzIdx: IntArray,
    v0: FloatArray, v1: FloatArray, v2: FloatArray, v3: FloatArray,
) {
    var cnt = 0
    for (c in 0 until cols) {
        val a0 = h0[c]; val a1 = h1[c]; val a2 = h2[c]; val a3 = h3[c]
        if (a0 > 0f || a1 > 0f || a2 > 0f || a3 > 0f) {
            nzIdx[cnt] = c
            v0[cnt] = if (a0 > 0f) a0 * scale else 0f
            v1[cnt] = if (a1 > 0f) a1 * scale else 0f
            v2[cnt] = if (a2 > 0f) a2 * scale else 0f
            v3[cnt] = if (a3 > 0f) a3 * scale else 0f
            cnt++
        }
    }
    System.arraycopy(bias, 0, y0, 0, rows)
    System.arraycopy(bias, 0, y1, 0, rows)
    System.arraycopy(bias, 0, y2, 0, rows)
    System.arraycopy(bias, 0, y3, 0, rows)
    var k = 0
    val lim2 = cnt - 1
    while (k < lim2) {
        val a0 = v0[k]; val a1 = v1[k]; val a2 = v2[k]; val a3 = v3[k]
        val b0 = v0[k + 1]; val b1 = v1[k + 1]; val b2 = v2[k + 1]; val b3 = v3[k + 1]
        val w0 = wt[nzIdx[k]]; val w1 = wt[nzIdx[k + 1]]
        for (r in 0 until rows) {
            val u = w0[r].toFloat()
            val v = w1[r].toFloat()
            y0[r] = Math.fma(b0, v, Math.fma(a0, u, y0[r]))
            y1[r] = Math.fma(b1, v, Math.fma(a1, u, y1[r]))
            y2[r] = Math.fma(b2, v, Math.fma(a2, u, y2[r]))
            y3[r] = Math.fma(b3, v, Math.fma(a3, u, y3[r]))
        }
        k += 2
    }
    if (k < cnt) {
        val a0 = v0[k]; val a1 = v1[k]; val a2 = v2[k]; val a3 = v3[k]
        val w0 = wt[nzIdx[k]]
        for (r in 0 until rows) {
            val u = w0[r].toFloat()
            y0[r] = Math.fma(a0, u, y0[r])
            y1[r] = Math.fma(a1, u, y1[r])
            y2[r] = Math.fma(a2, u, y2[r])
            y3[r] = Math.fma(a3, u, y3[r])
        }
    }
}

internal fun marianSparseReluI8B3(
    wt: Array<ByteArray>,
    bias: FloatArray,
    h0: FloatArray, h1: FloatArray, h2: FloatArray,
    scale: Float,
    y0: FloatArray, y1: FloatArray, y2: FloatArray,
    cols: Int,
    rows: Int,
    nzIdx: IntArray,
    v0: FloatArray, v1: FloatArray, v2: FloatArray,
) {
    var cnt = 0
    for (c in 0 until cols) {
        val a0 = h0[c]; val a1 = h1[c]; val a2 = h2[c]
        if (a0 > 0f || a1 > 0f || a2 > 0f) {
            nzIdx[cnt] = c
            v0[cnt] = if (a0 > 0f) a0 * scale else 0f
            v1[cnt] = if (a1 > 0f) a1 * scale else 0f
            v2[cnt] = if (a2 > 0f) a2 * scale else 0f
            cnt++
        }
    }
    System.arraycopy(bias, 0, y0, 0, rows)
    System.arraycopy(bias, 0, y1, 0, rows)
    System.arraycopy(bias, 0, y2, 0, rows)
    var k = 0
    val lim2 = cnt - 1
    while (k < lim2) {
        val a0 = v0[k]; val a1 = v1[k]; val a2 = v2[k]
        val b0 = v0[k + 1]; val b1 = v1[k + 1]; val b2 = v2[k + 1]
        val w0 = wt[nzIdx[k]]; val w1 = wt[nzIdx[k + 1]]
        for (r in 0 until rows) {
            val u = w0[r].toFloat()
            val v = w1[r].toFloat()
            y0[r] = Math.fma(b0, v, Math.fma(a0, u, y0[r]))
            y1[r] = Math.fma(b1, v, Math.fma(a1, u, y1[r]))
            y2[r] = Math.fma(b2, v, Math.fma(a2, u, y2[r]))
        }
        k += 2
    }
    if (k < cnt) {
        val a0 = v0[k]; val a1 = v1[k]; val a2 = v2[k]
        val w0 = wt[nzIdx[k]]
        for (r in 0 until rows) {
            val u = w0[r].toFloat()
            y0[r] = Math.fma(a0, u, y0[r])
            y1[r] = Math.fma(a1, u, y1[r])
            y2[r] = Math.fma(a2, u, y2[r])
        }
    }
}

internal fun marianSparseReluI8B2(
    wt: Array<ByteArray>,
    bias: FloatArray,
    h0: FloatArray, h1: FloatArray,
    scale: Float,
    y0: FloatArray, y1: FloatArray,
    cols: Int,
    rows: Int,
    nzIdx: IntArray,
    v0: FloatArray, v1: FloatArray,
) {
    var cnt = 0
    for (c in 0 until cols) {
        val a0 = h0[c]; val a1 = h1[c]
        if (a0 > 0f || a1 > 0f) {
            nzIdx[cnt] = c
            v0[cnt] = if (a0 > 0f) a0 * scale else 0f
            v1[cnt] = if (a1 > 0f) a1 * scale else 0f
            cnt++
        }
    }
    System.arraycopy(bias, 0, y0, 0, rows)
    System.arraycopy(bias, 0, y1, 0, rows)
    var k = 0
    val lim2 = cnt - 1
    while (k < lim2) {
        val a0 = v0[k]; val a1 = v1[k]
        val b0 = v0[k + 1]; val b1 = v1[k + 1]
        val w0 = wt[nzIdx[k]]; val w1 = wt[nzIdx[k + 1]]
        for (r in 0 until rows) {
            val u = w0[r].toFloat()
            val v = w1[r].toFloat()
            y0[r] = Math.fma(b0, v, Math.fma(a0, u, y0[r]))
            y1[r] = Math.fma(b1, v, Math.fma(a1, u, y1[r]))
        }
        k += 2
    }
    if (k < cnt) {
        val a0 = v0[k]; val a1 = v1[k]
        val w0 = wt[nzIdx[k]]
        for (r in 0 until rows) {
            val u = w0[r].toFloat()
            y0[r] = Math.fma(a0, u, y0[r])
            y1[r] = Math.fma(a1, u, y1[r])
        }
    }
}

internal fun marianGemmI8(
    wt: Array<ByteArray>,
    xBatch: Array<FloatArray>,
    yBatch: Array<FloatArray>,
    count: Int,
    cols: Int,
    rows: Int,
) {
    var b = 0
    val limit4 = count - 3
    while (b < limit4) {
        marianGemmI8B4(wt, xBatch[b], xBatch[b + 1], xBatch[b + 2], xBatch[b + 3], yBatch[b], yBatch[b + 1], yBatch[b + 2], yBatch[b + 3], cols, rows)
        b += 4
    }
    when (count - b) {
        3 -> marianGemmI8B3(wt, xBatch[b], xBatch[b + 1], xBatch[b + 2], yBatch[b], yBatch[b + 1], yBatch[b + 2], cols, rows)
        2 -> marianGemmI8B2(wt, xBatch[b], xBatch[b + 1], yBatch[b], yBatch[b + 1], cols, rows)
        1 -> marianMatvecI8U2(wt, xBatch[b], yBatch[b], cols, rows)
    }
}

internal fun marianGemmI8B4(
    wt: Array<ByteArray>,
    x0: FloatArray, x1: FloatArray, x2: FloatArray, x3: FloatArray,
    y0: FloatArray, y1: FloatArray, y2: FloatArray, y3: FloatArray,
    cols: Int,
    rows: Int,
) {
    run {
        val a0 = x0[0]; val a1 = x1[0]; val a2 = x2[0]; val a3 = x3[0]
        val b0 = x0[1]; val b1 = x1[1]; val b2 = x2[1]; val b3 = x3[1]
        val w0 = wt[0]; val w1 = wt[1]
        for (r in 0 until rows) {
            val u = w0[r].toFloat()
            val v = w1[r].toFloat()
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
            val u = w0[r].toFloat()
            val v = w1[r].toFloat()
            y0[r] = Math.fma(b0, v, Math.fma(a0, u, y0[r]))
            y1[r] = Math.fma(b1, v, Math.fma(a1, u, y1[r]))
            y2[r] = Math.fma(b2, v, Math.fma(a2, u, y2[r]))
            y3[r] = Math.fma(b3, v, Math.fma(a3, u, y3[r]))
        }
        c += 2
    }
}

internal fun marianGemmI8B3(
    wt: Array<ByteArray>,
    x0: FloatArray, x1: FloatArray, x2: FloatArray,
    y0: FloatArray, y1: FloatArray, y2: FloatArray,
    cols: Int,
    rows: Int,
) {
    run {
        val a0 = x0[0]; val a1 = x1[0]; val a2 = x2[0]
        val b0 = x0[1]; val b1 = x1[1]; val b2 = x2[1]
        val w0 = wt[0]; val w1 = wt[1]
        for (r in 0 until rows) {
            val u = w0[r].toFloat()
            val v = w1[r].toFloat()
            y0[r] = Math.fma(b0, v, a0 * u)
            y1[r] = Math.fma(b1, v, a1 * u)
            y2[r] = Math.fma(b2, v, a2 * u)
        }
    }
    var c = 2
    while (c < cols) {
        val a0 = x0[c]; val a1 = x1[c]; val a2 = x2[c]
        val b0 = x0[c + 1]; val b1 = x1[c + 1]; val b2 = x2[c + 1]
        val w0 = wt[c]; val w1 = wt[c + 1]
        for (r in 0 until rows) {
            val u = w0[r].toFloat()
            val v = w1[r].toFloat()
            y0[r] = Math.fma(b0, v, Math.fma(a0, u, y0[r]))
            y1[r] = Math.fma(b1, v, Math.fma(a1, u, y1[r]))
            y2[r] = Math.fma(b2, v, Math.fma(a2, u, y2[r]))
        }
        c += 2
    }
}

internal fun marianGemmI8B2(
    wt: Array<ByteArray>,
    x0: FloatArray, x1: FloatArray,
    y0: FloatArray, y1: FloatArray,
    cols: Int,
    rows: Int,
) {
    run {
        val a0 = x0[0]; val a1 = x1[0]
        val b0 = x0[1]; val b1 = x1[1]
        val w0 = wt[0]; val w1 = wt[1]
        for (r in 0 until rows) {
            val u = w0[r].toFloat()
            val v = w1[r].toFloat()
            y0[r] = Math.fma(b0, v, a0 * u)
            y1[r] = Math.fma(b1, v, a1 * u)
        }
    }
    var c = 2
    while (c < cols) {
        val a0 = x0[c]; val a1 = x1[c]
        val b0 = x0[c + 1]; val b1 = x1[c + 1]
        val w0 = wt[c]; val w1 = wt[c + 1]
        for (r in 0 until rows) {
            val u = w0[r].toFloat()
            val v = w1[r].toFloat()
            y0[r] = Math.fma(b0, v, Math.fma(a0, u, y0[r]))
            y1[r] = Math.fma(b1, v, Math.fma(a1, u, y1[r]))
        }
        c += 2
    }
}

internal fun marianGemmBiasI8(
    wt: Array<ByteArray>,
    bias: FloatArray,
    xBatch: Array<FloatArray>,
    yBatch: Array<FloatArray>,
    count: Int,
    cols: Int,
    rows: Int,
) {
    var b = 0
    val limit4 = count - 3
    while (b < limit4) {
        marianGemmBiasI8B4(wt, bias, xBatch[b], xBatch[b + 1], xBatch[b + 2], xBatch[b + 3], yBatch[b], yBatch[b + 1], yBatch[b + 2], yBatch[b + 3], cols, rows)
        b += 4
    }
    when (count - b) {
        3 -> marianGemmBiasI8B3(wt, bias, xBatch[b], xBatch[b + 1], xBatch[b + 2], yBatch[b], yBatch[b + 1], yBatch[b + 2], cols, rows)
        2 -> marianGemmBiasI8B2(wt, bias, xBatch[b], xBatch[b + 1], yBatch[b], yBatch[b + 1], cols, rows)
        1 -> marianMatvecBiasI8U2(wt, bias, xBatch[b], yBatch[b], cols, rows)
    }
}

internal fun marianGemmBiasI8B4(
    wt: Array<ByteArray>,
    bias: FloatArray,
    x0: FloatArray, x1: FloatArray, x2: FloatArray, x3: FloatArray,
    y0: FloatArray, y1: FloatArray, y2: FloatArray, y3: FloatArray,
    cols: Int,
    rows: Int,
) {
    run {
        val a0 = x0[0]; val a1 = x1[0]; val a2 = x2[0]; val a3 = x3[0]
        val b0 = x0[1]; val b1 = x1[1]; val b2 = x2[1]; val b3 = x3[1]
        val w0 = wt[0]; val w1 = wt[1]
        for (r in 0 until rows) {
            val bi = bias[r]
            val u = w0[r].toFloat()
            val v = w1[r].toFloat()
            y0[r] = Math.fma(b0, v, Math.fma(a0, u, bi))
            y1[r] = Math.fma(b1, v, Math.fma(a1, u, bi))
            y2[r] = Math.fma(b2, v, Math.fma(a2, u, bi))
            y3[r] = Math.fma(b3, v, Math.fma(a3, u, bi))
        }
    }
    var c = 2
    while (c < cols) {
        val a0 = x0[c]; val a1 = x1[c]; val a2 = x2[c]; val a3 = x3[c]
        val b0 = x0[c + 1]; val b1 = x1[c + 1]; val b2 = x2[c + 1]; val b3 = x3[c + 1]
        val w0 = wt[c]; val w1 = wt[c + 1]
        for (r in 0 until rows) {
            val u = w0[r].toFloat()
            val v = w1[r].toFloat()
            y0[r] = Math.fma(b0, v, Math.fma(a0, u, y0[r]))
            y1[r] = Math.fma(b1, v, Math.fma(a1, u, y1[r]))
            y2[r] = Math.fma(b2, v, Math.fma(a2, u, y2[r]))
            y3[r] = Math.fma(b3, v, Math.fma(a3, u, y3[r]))
        }
        c += 2
    }
}

internal fun marianGemmBiasI8B3(
    wt: Array<ByteArray>,
    bias: FloatArray,
    x0: FloatArray, x1: FloatArray, x2: FloatArray,
    y0: FloatArray, y1: FloatArray, y2: FloatArray,
    cols: Int,
    rows: Int,
) {
    run {
        val a0 = x0[0]; val a1 = x1[0]; val a2 = x2[0]
        val b0 = x0[1]; val b1 = x1[1]; val b2 = x2[1]
        val w0 = wt[0]; val w1 = wt[1]
        for (r in 0 until rows) {
            val bi = bias[r]
            val u = w0[r].toFloat()
            val v = w1[r].toFloat()
            y0[r] = Math.fma(b0, v, Math.fma(a0, u, bi))
            y1[r] = Math.fma(b1, v, Math.fma(a1, u, bi))
            y2[r] = Math.fma(b2, v, Math.fma(a2, u, bi))
        }
    }
    var c = 2
    while (c < cols) {
        val a0 = x0[c]; val a1 = x1[c]; val a2 = x2[c]
        val b0 = x0[c + 1]; val b1 = x1[c + 1]; val b2 = x2[c + 1]
        val w0 = wt[c]; val w1 = wt[c + 1]
        for (r in 0 until rows) {
            val u = w0[r].toFloat()
            val v = w1[r].toFloat()
            y0[r] = Math.fma(b0, v, Math.fma(a0, u, y0[r]))
            y1[r] = Math.fma(b1, v, Math.fma(a1, u, y1[r]))
            y2[r] = Math.fma(b2, v, Math.fma(a2, u, y2[r]))
        }
        c += 2
    }
}

internal fun marianGemmBiasI8B2(
    wt: Array<ByteArray>,
    bias: FloatArray,
    x0: FloatArray, x1: FloatArray,
    y0: FloatArray, y1: FloatArray,
    cols: Int,
    rows: Int,
) {
    run {
        val a0 = x0[0]; val a1 = x1[0]
        val b0 = x0[1]; val b1 = x1[1]
        val w0 = wt[0]; val w1 = wt[1]
        for (r in 0 until rows) {
            val bi = bias[r]
            val u = w0[r].toFloat()
            val v = w1[r].toFloat()
            y0[r] = Math.fma(b0, v, Math.fma(a0, u, bi))
            y1[r] = Math.fma(b1, v, Math.fma(a1, u, bi))
        }
    }
    var c = 2
    while (c < cols) {
        val a0 = x0[c]; val a1 = x1[c]
        val b0 = x0[c + 1]; val b1 = x1[c + 1]
        val w0 = wt[c]; val w1 = wt[c + 1]
        for (r in 0 until rows) {
            val u = w0[r].toFloat()
            val v = w1[r].toFloat()
            y0[r] = Math.fma(b0, v, Math.fma(a0, u, y0[r]))
            y1[r] = Math.fma(b1, v, Math.fma(a1, u, y1[r]))
        }
        c += 2
    }
}
