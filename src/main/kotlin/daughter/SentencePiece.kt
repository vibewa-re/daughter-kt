package daughter

import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.StandardCharsets
import java.nio.file.Files
import java.nio.file.Path

/**
 * Pure-Kotlin SentencePiece Unigram tokenizer compatible with `.spm` ModelProto files.
 *
 * Implements the exact Darts Double-Array Trie `precompiled_charsmap` normalizer (`nmt_nfkc`),
 * prefix-trie Viterbi Unigram segmentation with `<0xXX>` UTF-8 byte fallback, and detokenization.
 */
internal class SentencePiece private constructor(
    private val pieces: Array<String>,
    private val scores: FloatArray,
    private val types: ByteArray,
    private val byteIds: IntArray, // [256] -> token id (or unkId)
    private val trieArray: IntArray?,
    private val normalizedBlob: ByteArray?,
    private val addDummyPrefix: Boolean,
    private val removeExtraWhitespaces: Boolean,
    private val escapeWhitespaces: Boolean,
    private val eosId: Int,
    private val unkId: Int,
    private val unkSurface: String,
    private val minScore: Float,
    private val vocabTrie: PrefixTrie,
) {
    val vocabSize: Int get() = pieces.size

    fun normalize(text: String): String {
        val normalized = if (trieArray != null && normalizedBlob != null) {
            applyCharsMap(text, trieArray, normalizedBlob)
        } else {
            text
        }
        val sb = StringBuilder(normalized.length + 2)
        var inSpace = removeExtraWhitespaces // skip leading whitespace when removeExtraWhitespaces=true
        var i = 0
        while (i < normalized.length) {
            val ch = normalized[i]
            if (isSpace(ch)) {
                if (!removeExtraWhitespaces) {
                    sb.append(if (escapeWhitespaces) SPACE_MARKER else ch)
                } else if (!inSpace) {
                    sb.append(if (escapeWhitespaces) SPACE_MARKER else ' ')
                    inSpace = true
                }
            } else {
                sb.append(ch)
                inSpace = false
            }
            i++
        }
        if (removeExtraWhitespaces && sb.isNotEmpty() && sb[sb.length - 1] == (if (escapeWhitespaces) SPACE_MARKER else ' ')) {
            sb.setLength(sb.length - 1)
        }
        if (sb.isEmpty()) return ""
        if (addDummyPrefix && escapeWhitespaces) {
            return "$SPACE_MARKER$sb"
        }
        return sb.toString()
    }

    /** Encodes [text] into token IDs terminated by `eosId` (`</s>`). */
    fun encode(text: String): IntArray {
        val norm = normalize(text)
        if (norm.isEmpty()) return intArrayOf(eosId)

        val n = norm.length
        val bestScore = FloatArray(n + 1) { Float.NEGATIVE_INFINITY }
        val prevPos = IntArray(n + 1)
        val bestId = IntArray(n + 1) { -1 }
        bestScore[0] = 0f
        val unkPenalty = minScore - 10f

        val trie = vocabTrie
        var i = 0
        while (i < n) {
            val baseScore = bestScore[i]
            if (baseScore > Float.NEGATIVE_INFINITY) {
                var matchedAny = false
                var node = 0
                var j = i
                while (j < n) {
                    node = trie.step(node, norm[j])
                    if (node < 0) break
                    j++
                    val pid = trie.tokenId(node)
                    if (pid >= 0) {
                        matchedAny = true
                        val sc = baseScore + scores[pid]
                        if (sc > bestScore[j]) {
                            bestScore[j] = sc
                            prevPos[j] = i
                            bestId[j] = pid
                        }
                    }
                }
                if (!matchedAny) {
                    // Advance by one Unicode code point (never split a surrogate pair).
                    val charLen = Character.charCount(norm.codePointAt(i))
                    val next = (i + charLen).coerceAtMost(n)
                    val sc = baseScore + unkPenalty
                    if (sc > bestScore[next]) {
                        bestScore[next] = sc
                        prevPos[next] = i
                        bestId[next] = -1
                    }
                }
            }
            i++
        }

        // Backtrack reversed segment list
        val revIds = IntArray(n * 4 + 1)
        var count = 0
        var pos = n
        while (pos > 0) {
            val prev = prevPos[pos]
            val pid = bestId[pos]
            if (pid >= 0) {
                revIds[count++] = pid
            } else {
                // UTF-8 byte fallback
                val bytes = norm.substring(prev, pos).toByteArray(StandardCharsets.UTF_8)
                for (bIdx in bytes.size - 1 downTo 0) {
                    revIds[count++] = byteIds[bytes[bIdx].toInt() and 0xFF]
                }
            }
            pos = prev
        }

        val out = IntArray(count + 1)
        for (k in 0 until count) {
            out[k] = revIds[count - 1 - k]
        }
        out[count] = eosId
        return out
    }

    /** Decodes token IDs (stopping at `eosId`) back into a UTF-8 string. */
    fun decode(ids: IntArray, length: Int = ids.size): String {
        val baos = ByteArrayOutputStream(length * 4)
        for (i in 0 until length) {
            val tid = ids[i]
            if (tid == eosId) break
            if (tid < 0 || tid >= pieces.size) continue
            when (types[tid].toInt()) {
                TYPE_BYTE -> {
                    val p = pieces[tid]
                    if (p.length == 6 && p.startsWith("<0x") && p[5] == '>') {
                        val b = p.substring(3, 5).toIntOrNull(16)
                        if (b != null) baos.write(b)
                    }
                }
                TYPE_UNKNOWN -> baos.write(unkSurface.toByteArray(StandardCharsets.UTF_8))
                TYPE_CONTROL -> {} // skip control tokens
                else -> baos.write(pieces[tid].toByteArray(StandardCharsets.UTF_8))
            }
        }
        val raw = baos.toString(StandardCharsets.UTF_8)
        if (!escapeWhitespaces) return raw
        val replaced = raw.replace(SPACE_MARKER, ' ')
        return if (addDummyPrefix && replaced.startsWith(' ')) replaced.substring(1) else replaced
    }

    private fun applyCharsMap(text: String, trie: IntArray, blob: ByteArray): String {
        val raw = text.toByteArray(StandardCharsets.UTF_8)
        val n = raw.size
        val out = ByteArrayOutputStream(n + 16)
        val trieLen = trie.size
        var i = 0
        while (i < n) {
            var nodePos = 0
            var bestLen = 0
            var bestVal = -1
            var unit = trie[0]
            var j = i
            while (j < n) {
                val b = raw[j].toInt() and 0xFF
                if (b == 0) break
                val offset = (unit ushr 10) shl ((unit and (1 shl 9)) ushr 6)
                nodePos = nodePos xor offset xor b
                if (nodePos < 0 || nodePos >= trieLen) break
                unit = trie[nodePos]
                if ((unit and 0xFF) != b) break
                j++
                if ((unit and (1 shl 8)) != 0) {
                    val leafOffset = (unit ushr 10) shl ((unit and (1 shl 9)) ushr 6)
                    val leafPos = nodePos xor leafOffset
                    if (leafPos in 0 until trieLen) {
                        bestVal = trie[leafPos] and 0x7FFFFFFF
                        bestLen = j - i
                    }
                }
            }
            if (bestLen > 0 && bestVal >= 0 && bestVal < blob.size) {
                var end = bestVal
                while (end < blob.size && blob[end].toInt() != 0) end++
                out.write(blob, bestVal, end - bestVal)
                i += bestLen
            } else {
                val b0 = raw[i].toInt() and 0xFF
                val cLen = when {
                    b0 < 0x80 -> 1
                    b0 < 0xE0 -> 2
                    b0 < 0xF0 -> 3
                    else -> 4
                }.coerceAtMost(n - i)
                out.write(raw, i, cLen)
                i += cLen
            }
        }
        return out.toString(StandardCharsets.UTF_8)
    }

    /** Compact flat char prefix trie for fast zero-allocation Unigram Viterbi matching. */
    private class PrefixTrie(pieces: Array<String>, types: ByteArray) {
        // Each node stores sorted parallel arrays of child chars & child node indices (tiny fanout for non-root).
        private val rootChildren = IntArray(65536) { -1 }
        private val tokenIds: IntArray
        private val childOffsets: IntArray
        private val childCounts: IntArray
        private val childChars: CharArray
        private val childNodes: IntArray

        init {
            // Build temporary mutable trie, then flatten into compact arrays.
            class Node {
                var tokenId = -1
                var children: HashMap<Char, Int>? = null
            }
            val nodes = ArrayList<Node>(pieces.size * 2)
            nodes.add(Node()) // root = 0

            for (id in pieces.indices) {
                val tp = types[id].toInt()
                if (tp != TYPE_NORMAL && tp != TYPE_USER_DEFINED) continue
                val p = pieces[id]
                if (p.isEmpty()) continue
                var cur = 0
                for (k in 0 until p.length) {
                    val ch = p[k]
                    if (cur == 0) {
                        var next = rootChildren[ch.code]
                        if (next < 0) {
                            next = nodes.size
                            nodes.add(Node())
                            rootChildren[ch.code] = next
                        }
                        cur = next
                    } else {
                        val map = nodes[cur].children ?: HashMap<Char, Int>(4).also { nodes[cur].children = it }
                        var next = map[ch]
                        if (next == null) {
                            next = nodes.size
                            nodes.add(Node())
                            map[ch] = next
                        }
                        cur = next
                    }
                }
                if (nodes[cur].tokenId < 0) nodes[cur].tokenId = id
            }

            val numNodes = nodes.size
            tokenIds = IntArray(numNodes)
            childOffsets = IntArray(numNodes)
            childCounts = IntArray(numNodes)
            var totalEdges = 0
            for (n in 1 until numNodes) {
                totalEdges += nodes[n].children?.size ?: 0
            }
            childChars = CharArray(totalEdges)
            childNodes = IntArray(totalEdges)
            var edgePos = 0
            for (n in 0 until numNodes) {
                val node = nodes[n]
                tokenIds[n] = node.tokenId
                val map = if (n == 0) null else node.children
                if (map != null && map.isNotEmpty()) {
                    val entries = map.entries.sortedBy { it.key }
                    childOffsets[n] = edgePos
                    childCounts[n] = entries.size
                    for (e in entries) {
                        childChars[edgePos] = e.key
                        childNodes[edgePos] = e.value
                        edgePos++
                    }
                }
            }
        }

        fun step(node: Int, ch: Char): Int {
            if (node == 0) return rootChildren[ch.code]
            val count = childCounts[node]
            if (count == 0) return -1
            val start = childOffsets[node]
            if (count <= 8) {
                for (i in start until start + count) {
                    if (childChars[i] == ch) return childNodes[i]
                }
                return -1
            }
            var lo = start
            var hi = start + count - 1
            while (lo <= hi) {
                val mid = (lo + hi) ushr 1
                val c = childChars[mid]
                when {
                    c < ch -> lo = mid + 1
                    c > ch -> hi = mid - 1
                    else -> return childNodes[mid]
                }
            }
            return -1
        }

        fun tokenId(node: Int): Int = tokenIds[node]
    }

    companion object {
        private const val SPACE_MARKER = '\u2581'
        private const val TYPE_NORMAL = 1
        private const val TYPE_UNKNOWN = 2
        private const val TYPE_CONTROL = 3
        private const val TYPE_USER_DEFINED = 4
        private const val TYPE_BYTE = 6
        private const val MAX_SPM_BYTES = 16 * 1024 * 1024 // 16 MB safety cap

        fun load(path: Path): SentencePiece {
            val size = Files.size(path)
            require(size in 1..MAX_SPM_BYTES) { "Invalid SentencePiece model size: $size" }
            return parse(Files.readAllBytes(path))
        }

        fun parse(data: ByteArray): SentencePiece {
            val pieceList = ArrayList<String>(32000)
            val scoreList = ArrayList<Float>(32000)
            val typeList = ArrayList<Byte>(32000)
            var trieArray: IntArray? = null
            var normalizedBlob: ByteArray? = null
            var addDummyPrefix = true
            var removeExtraWhitespaces = true
            var escapeWhitespaces = true
            var eosId = 0
            var unkId = 1
            var unkSurface = " \u2047 "

            val r = ProtoReader(data, 0, data.size)
            while (r.hasRemaining()) {
                val tag = r.readVarint()
                val field = (tag ushr 3).toInt()
                val wire = (tag and 7L).toInt()
                when (field) {
                    1 -> { // SentencePiece
                        require(wire == 2) { "Bad SentencePiece wire type" }
                        val len = r.readLen()
                        val sub = ProtoReader(data, r.pos, r.pos + len)
                        r.pos += len
                        var p = ""
                        var sc = 0f
                        var tp = TYPE_NORMAL
                        while (sub.hasRemaining()) {
                            val pt = sub.readVarint()
                            val pf = (pt ushr 3).toInt()
                            val pw = (pt and 7L).toInt()
                            when (pf) {
                                1 -> p = sub.readString()
                                2 -> sc = sub.readFloat()
                                3 -> tp = sub.readVarint().toInt()
                                else -> sub.skip(pw)
                            }
                        }
                        pieceList.add(p)
                        scoreList.add(sc)
                        typeList.add(tp.toByte())
                    }
                    2 -> { // TrainerSpec
                        require(wire == 2) { "Bad TrainerSpec wire type" }
                        val len = r.readLen()
                        val sub = ProtoReader(data, r.pos, r.pos + len)
                        r.pos += len
                        while (sub.hasRemaining()) {
                            val tt = sub.readVarint()
                            val tf = (tt ushr 3).toInt()
                            val tw = (tt and 7L).toInt()
                            when (tf) {
                                40 -> unkId = sub.readVarint().toInt()
                                42 -> eosId = sub.readVarint().toInt()
                                44 -> unkSurface = sub.readString()
                                else -> sub.skip(tw)
                            }
                        }
                    }
                    3 -> { // NormalizerSpec
                        require(wire == 2) { "Bad NormalizerSpec wire type" }
                        val len = r.readLen()
                        val sub = ProtoReader(data, r.pos, r.pos + len)
                        r.pos += len
                        while (sub.hasRemaining()) {
                            val nt = sub.readVarint()
                            val nf = (nt ushr 3).toInt()
                            val nw = (nt and 7L).toInt()
                            when (nf) {
                                2 -> { // precompiled_charsmap
                                    val cmapLen = sub.readLen()
                                    if (cmapLen >= 4) {
                                        val start = sub.pos
                                        val trieBytes = ByteBuffer.wrap(data, start, 4)
                                            .order(ByteOrder.LITTLE_ENDIAN).int
                                        require(trieBytes >= 0 && (trieBytes and 3) == 0 && 4 + trieBytes <= cmapLen) {
                                            "Corrupt precompiled_charsmap"
                                        }
                                        val tCount = trieBytes ushr 2
                                        val ta = IntArray(tCount)
                                        ByteBuffer.wrap(data, start + 4, trieBytes)
                                            .order(ByteOrder.LITTLE_ENDIAN).asIntBuffer().get(ta)
                                        trieArray = ta
                                        normalizedBlob = data.copyOfRange(start + 4 + trieBytes, start + cmapLen)
                                    }
                                    sub.pos += cmapLen
                                }
                                3 -> addDummyPrefix = sub.readVarint() != 0L
                                4 -> removeExtraWhitespaces = sub.readVarint() != 0L
                                5 -> escapeWhitespaces = sub.readVarint() != 0L
                                else -> sub.skip(nw)
                            }
                        }
                    }
                    else -> r.skip(wire)
                }
            }

            require(pieceList.isNotEmpty()) { "Empty SentencePiece vocabulary" }
            val pieces = pieceList.toTypedArray()
            val scores = FloatArray(scoreList.size) { scoreList[it] }
            val types = ByteArray(typeList.size) { typeList[it] }
            val byteIds = IntArray(256) { unkId }
            var minScore = Float.POSITIVE_INFINITY
            for (i in pieces.indices) {
                val tp = types[i].toInt()
                if (tp == TYPE_NORMAL && scores[i] < minScore) {
                    minScore = scores[i]
                } else if (tp == TYPE_BYTE) {
                    val p = pieces[i]
                    if (p.length == 6 && p.startsWith("<0x") && p[5] == '>') {
                        val b = p.substring(3, 5).toIntOrNull(16)
                        if (b != null) byteIds[b] = i
                    }
                }
            }
            if (!minScore.isFinite()) minScore = -10f
            return SentencePiece(
                pieces = pieces,
                scores = scores,
                types = types,
                byteIds = byteIds,
                trieArray = trieArray,
                normalizedBlob = normalizedBlob,
                addDummyPrefix = addDummyPrefix,
                removeExtraWhitespaces = removeExtraWhitespaces,
                escapeWhitespaces = escapeWhitespaces,
                eosId = eosId,
                unkId = unkId,
                unkSurface = unkSurface,
                minScore = minScore,
                vocabTrie = PrefixTrie(pieces, types),
            )
        }

        private fun isSpace(ch: Char): Boolean =
            ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\u000B' || ch == '\u000C' ||
                ch == '\u00A0' || ch == '\u3000' || Character.isWhitespace(ch)
    }

    private class ProtoReader(private val buf: ByteArray, var pos: Int, private val end: Int) {
        fun hasRemaining(): Boolean = pos < end

        fun readVarint(): Long {
            var res = 0L
            var shift = 0
            while (pos < end && shift < 64) {
                val b = buf[pos++].toInt() and 0xFF
                res = res or ((b and 0x7F).toLong() shl shift)
                if ((b and 0x80) == 0) return res
                shift += 7
            }
            throw IllegalArgumentException("Truncated protobuf varint")
        }

        fun readLen(): Int {
            val l = readVarint()
            require(l >= 0 && l <= (end - pos).toLong()) { "Invalid protobuf length: $l" }
            return l.toInt()
        }

        fun readString(): String {
            val len = readLen()
            val s = String(buf, pos, len, StandardCharsets.UTF_8)
            pos += len
            return s
        }

        fun readFloat(): Float {
            require(pos + 4 <= end) { "Truncated protobuf float" }
            val bits = (buf[pos].toInt() and 0xFF) or
                ((buf[pos + 1].toInt() and 0xFF) shl 8) or
                ((buf[pos + 2].toInt() and 0xFF) shl 16) or
                ((buf[pos + 3].toInt() and 0xFF) shl 24)
            pos += 4
            return java.lang.Float.intBitsToFloat(bits)
        }

        fun skip(wire: Int) {
            when (wire) {
                0 -> readVarint()
                1 -> { require(pos + 8 <= end) { "Truncated 64-bit field" }; pos += 8 }
                2 -> { val l = readLen(); pos += l }
                5 -> { require(pos + 4 <= end) { "Truncated 32-bit field" }; pos += 4 }
                else -> throw IllegalArgumentException("Unsupported protobuf wire type: $wire")
            }
        }
    }
}
