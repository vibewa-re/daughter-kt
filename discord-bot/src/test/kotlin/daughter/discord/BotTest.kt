package daughter.discord

import daughter.BilingualPoem
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class BotTest {
    @Test fun `reads settings including toggleable whitelist, admins, and cooldown`() {
        val config = Config.from(mapOf("DISCORD_TOKEN" to " abc ", "ALLOWED_USERS" to "123, 456,"))
        assertEquals("abc", config.token)
        assertEquals(setOf(123L, 456L), config.allowedUsers)
        assertEquals(setOf(123L, 456L), config.adminUsers)
        assertTrue(config.whitelistEnabled)
        assertEquals(Config.DEFAULT_COOLDOWN_SECONDS, config.userCooldownSeconds)
        assertTrue(config.isAllowed(123L, whitelistOn = true))
        assertFalse(config.isAllowed(999L, whitelistOn = true))
        assertTrue(config.isAllowed(999L, whitelistOn = false))
        assertTrue(config.isAdmin(123L))
        assertFalse(config.isAdmin(999L))

        val openWithAdmins = Config.from(
            mapOf(
                "DISCORD_TOKEN" to "abc",
                "ALLOWED_USERS" to "123",
                "WHITELIST_ENABLED" to "false",
                "ADMIN_USERS" to "42",
                "USER_COOLDOWN_SECONDS" to "5",
            ),
        )
        assertFalse(openWithAdmins.whitelistEnabled)
        assertEquals(setOf(42L), openWithAdmins.adminUsers)
        assertTrue(openWithAdmins.isAdmin(42L))
        assertFalse(openWithAdmins.isAdmin(123L))
        // Admins remain allowed even when whitelist is toggled ON at runtime
        assertTrue(openWithAdmins.isAllowed(42L, whitelistOn = true))
        assertTrue(openWithAdmins.isAllowed(123L, whitelistOn = true))
        assertFalse(openWithAdmins.isAllowed(999L, whitelistOn = true))
        assertTrue(openWithAdmins.isAllowed(999L, whitelistOn = false))
        assertEquals(5L, openWithAdmins.userCooldownSeconds)

        val starOpen = Config.from(mapOf("DISCORD_TOKEN" to "abc", "ALLOWED_USERS" to "*"))
        assertFalse(starOpen.whitelistEnabled)
        assertTrue(starOpen.adminUsers.isEmpty())

        assertFailsWith<IllegalArgumentException> { Config.from(mapOf("ALLOWED_USERS" to "123")) }
        assertFailsWith<IllegalArgumentException> { Config.from(mapOf("DISCORD_TOKEN" to "abc")) }
        assertFailsWith<IllegalArgumentException> { Config.from(mapOf("DISCORD_TOKEN" to "abc", "ALLOWED_USERS" to "not-a-user-id")) }
        assertFailsWith<IllegalArgumentException> {
            Config.from(mapOf("DISCORD_TOKEN" to "abc", "ALLOWED_USERS" to "*", "WHITELIST_ENABLED" to "true"))
        }
        assertFailsWith<IllegalArgumentException> {
            Config.from(mapOf("DISCORD_TOKEN" to "abc", "ALLOWED_USERS" to "*", "WHITELIST_ENABLED" to "maybe"))
        }
        assertFailsWith<IllegalArgumentException> {
            Config.from(mapOf("DISCORD_TOKEN" to "abc", "ALLOWED_USERS" to "*", "USER_COOLDOWN_SECONDS" to "-1"))
        }
        assertFailsWith<IllegalArgumentException> {
            Config.from(mapOf("DISCORD_TOKEN" to "abc", "ALLOWED_USERS" to "*", "USER_COOLDOWN_SECONDS" to "99999"))
        }
    }

    @Test fun `commands install to servers and users with all options`() {
        assertEquals(setOf("daughter", "daughter-stats", "daughter-whitelist"), allCommands.map { it.name }.toSet())
        for (cmd in allCommands) {
            val data = cmd.toData()
            assertEquals(setOf("0", "1"), data.getArray("integration_types").map { it.toString() }.toSet())
            assertEquals(setOf("0", "1", "2"), data.getArray("contexts").map { it.toString() }.toSet())
        }
        assertEquals(
            setOf("prompt", "temperature", "length", "seed", "language", "new_poem", "full", "ephemeral"),
            command.options.map { it.name }.toSet(),
        )
        assertEquals(listOf("ephemeral"), statsCommand.options.map { it.name })
        assertEquals(listOf("enabled"), whitelistCommand.options.map { it.name })
    }

    @Test fun `validates request bounds strictly`() {
        PoemRequest(prompt = "moon", length = 1024, temperature = 1.6, seed = 0xFFFFFFFFL).validated()
        assertFailsWith<IllegalArgumentException> { PoemRequest(prompt = "a".repeat(257)).validated() }
        assertFailsWith<IllegalArgumentException> { PoemRequest(length = 0).validated() }
        assertFailsWith<IllegalArgumentException> { PoemRequest(length = 1025).validated() }
        assertFailsWith<IllegalArgumentException> { PoemRequest(temperature = Double.NaN).validated() }
        assertFailsWith<IllegalArgumentException> { PoemRequest(temperature = 2.0).validated() }
        assertFailsWith<IllegalArgumentException> { PoemRequest(seed = -1L).validated() }
        assertFailsWith<IllegalArgumentException> { PoemRequest(seed = 0x1_0000_0000L).validated() }
    }

    @Test fun `renders language modes, settings footer, and sanitizes hostile text`() {
        val poem = BilingualPoem("嗨", "嗨。", "Hi *there*.", 3, setOf("嗨"))
        val both = render("*hi*\n\u202Espoof", poem)
        assertEquals("\\*hi\\*spoof", both.title)
        assertEquals("嗨。\n\nHi \\*there\\*.", both.description)
        assertEquals("seed 3 · could not read 嗨", both.footer?.text)

        val zhOnly = render(PoemRequest(language = LanguageMode.CHINESE, temperature = 1.2, length = 200, newPoem = false, full = true), poem)
        assertEquals("嗨。", zhOnly.description)
        assertEquals("seed 3 · temp 1.20 · len 200 · continuation · full · could not read 嗨", zhOnly.footer?.text)

        val enOnly = render(PoemRequest(language = LanguageMode.ENGLISH), poem)
        assertEquals("Hi \\*there\\*.", enOnly.description)

        render("", BilingualPoem("", "", "", 3, emptySet()))
        val huge = render("*".repeat(256), BilingualPoem("", "花".repeat(500), "a*".repeat(9000), 3, emptySet()))
        assertTrue(huge.isSendable)
    }

    @Test fun `counts input tokens accurately`() {
        assertEquals(1, countInputTokens("", newPoem = true))
        assertEquals(1, countInputTokens("", newPoem = false))
        assertEquals(5, countInputTokens("今夜的月", newPoem = true))
        assertEquals(4, countInputTokens("今夜的月", newPoem = false))
        assertEquals(4, countInputTokens("~今夜月", newPoem = true))
        assertEquals(2, countInputTokens("😀", newPoem = true))
    }

    @Test fun `tracks token in-out stats, leaderboards, and stays bounded`() {
        val stats = UsageStats(maxTrackedUsers = 3)
        val emptyEmbed = renderStats(stats.snapshot(), whitelistEnabled = true)
        assertTrue(emptyEmbed.isSendable)
        assertTrue("No poems" in emptyEmbed.description.orEmpty())

        stats.record(userId = 10L, tokensIn = 200, tokensOut = 80)
        stats.record(userId = 20L, tokensIn = 10, tokensOut = 1024)
        stats.record(userId = 30L, tokensIn = 5, tokensOut = 10)
        // 4th user triggers eviction of lowest-usage user (30L), preserving top users (10L, 20L)
        stats.record(userId = 40L, tokensIn = 50, tokensOut = 100)

        val snap = stats.snapshot(topN = 5)
        assertEquals(4L, snap.totalRequests)
        assertEquals(265L, snap.totalTokensIn)
        assertEquals(1214L, snap.totalTokensOut)
        assertEquals(200, snap.maxSingleIn)
        assertEquals(10L, snap.maxSingleInUser)
        assertEquals(1024, snap.maxSingleOut)
        assertEquals(20L, snap.maxSingleOutUser)
        assertEquals(3, snap.trackedUsers)
        assertEquals(10L, snap.topByIn.first().userId)
        assertEquals(20L, snap.topByOut.first().userId)

        val embed = renderStats(snap, whitelistEnabled = false)
        assertTrue(embed.isSendable)
        assertTrue("200" in embed.description.orEmpty())
        assertTrue("1,024" in embed.description.orEmpty())
        assertEquals(listOf("Most Tokens In", "Most Tokens Out"), embed.fields.map { it.name })
        assertTrue("whitelist: OFF" in embed.footer?.text.orEmpty())
    }

    @Test fun `rate limiter enforces per-user cooldown and stays bounded`() {
        var now = 1_000_000_000L
        val limiter = RateLimiter(cooldownNanos = 3_000_000_000L, maxTrackedUsers = 4) { now }
        assertEquals(0L, limiter.checkAndRecord(1L))
        assertTrue(limiter.checkAndRecord(1L) in 2999L..3000L)
        assertEquals(0L, limiter.checkAndRecord(2L))
        now += 3_000_000_000L
        assertEquals(0L, limiter.checkAndRecord(1L))

        for (u in 10L..50L) assertEquals(0L, limiter.checkAndRecord(u))
    }

    @Test fun `reroll store enforces ownership, clears seed, and expires`() {
        var now = 0L
        val store = RerollStore(maxEntries = 2, ttlNanos = 1000L) { now }
        val id = store.put(42L, PoemRequest(prompt = "moon", seed = 999L, temperature = 1.1))

        val (wrongReq, wrongOwner) = store.get(id, requesterId = 77L)
        assertNull(wrongReq)
        assertTrue(wrongOwner)

        val (okReq, notWrong) = store.get(id, requesterId = 42L)
        assertNotNull(okReq)
        assertFalse(notWrong)
        assertNull(okReq.seed)
        assertEquals("moon", okReq.prompt)
        assertEquals(1.1, okReq.temperature)

        now = 2000L
        val (expiredReq, expiredWrong) = store.get(id, requesterId = 42L)
        assertNull(expiredReq)
        assertFalse(expiredWrong)
    }
}
