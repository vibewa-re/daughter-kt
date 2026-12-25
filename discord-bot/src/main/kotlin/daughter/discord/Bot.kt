package daughter.discord

import daughter.BilingualDaughter
import daughter.BilingualPoem
import daughter.Daughter
import daughter.Translator
import net.dv8tion.jda.api.EmbedBuilder
import net.dv8tion.jda.api.JDABuilder
import net.dv8tion.jda.api.components.actionrow.ActionRow
import net.dv8tion.jda.api.components.buttons.Button
import net.dv8tion.jda.api.entities.MessageEmbed
import net.dv8tion.jda.api.events.interaction.command.SlashCommandInteractionEvent
import net.dv8tion.jda.api.events.interaction.component.ButtonInteractionEvent
import net.dv8tion.jda.api.exceptions.InvalidTokenException
import net.dv8tion.jda.api.hooks.ListenerAdapter
import net.dv8tion.jda.api.interactions.IntegrationType
import net.dv8tion.jda.api.interactions.InteractionContextType
import net.dv8tion.jda.api.interactions.commands.Command
import net.dv8tion.jda.api.interactions.commands.OptionType
import net.dv8tion.jda.api.interactions.commands.build.Commands
import net.dv8tion.jda.api.interactions.commands.build.OptionData
import net.dv8tion.jda.api.interactions.commands.build.SlashCommandData
import net.dv8tion.jda.api.utils.MarkdownSanitizer
import org.slf4j.LoggerFactory
import java.security.SecureRandom
import java.util.Locale
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.system.exitProcess

private val log = LoggerFactory.getLogger("daughter")

internal enum class LanguageMode(val wire: String, val label: String) {
    BOTH("both", "Chinese + English"),
    CHINESE("chinese", "Chinese only"),
    ENGLISH("english", "English only"),
    ;

    companion object {
        fun parse(value: String?): LanguageMode =
            entries.firstOrNull { it.wire == value } ?: BOTH
    }
}

internal data class PoemRequest(
    val prompt: String = "",
    val length: Int = 80,
    val temperature: Double = 0.85,
    val seed: Long? = null,
    val newPoem: Boolean = true,
    val language: LanguageMode = LanguageMode.BOTH,
    val full: Boolean = false,
    val ephemeral: Boolean = false,
) {
    fun validated(): PoemRequest {
        require(prompt.codePointCount(0, prompt.length) <= BilingualDaughter.MAX_PROMPT && prompt.length <= BilingualDaughter.MAX_PROMPT * 2) {
            "Prompt must be at most ${BilingualDaughter.MAX_PROMPT} characters."
        }
        require(length in 1..1024) { "Length must be between 1 and 1024." }
        require(temperature.isFinite() && temperature in 0.1..1.6) { "Temperature must be between 0.1 and 1.6." }
        if (seed != null) require(seed in 0..0xFFFFFFFFL) { "Seed must be between 0 and 4294967295." }
        return this
    }
}

/** Usable both as a server bot and from a user's own account across DMs, group chats, and servers. */
internal val command: SlashCommandData = Commands.slash("daughter", "Write a Traditional Chinese poem (with optional English translation)")
    .setIntegrationTypes(IntegrationType.GUILD_INSTALL, IntegrationType.USER_INSTALL)
    .setContexts(InteractionContextType.ALL)
    .addOptions(
        OptionData(OptionType.STRING, "prompt", "Opening line, in English or Chinese. Leave out for a surprise.")
            .setMaxLength(BilingualDaughter.MAX_PROMPT),
        OptionData(OptionType.NUMBER, "temperature", "Randomness: 0.1 repeats, 1.6 rambles (default 0.85)")
            .setRequiredRange(0.1, 1.6),
        OptionData(OptionType.INTEGER, "length", "New characters, 1 to 1024 (default 80)")
            .setRequiredRange(1, 1024),
        OptionData(OptionType.INTEGER, "seed", "Repeat an earlier poem (0 to 4294967295)")
            .setRequiredRange(0, 0xFFFFFFFFL),
        OptionData(OptionType.STRING, "language", "Output language (default: Chinese + English)")
            .addChoices(LanguageMode.entries.map { Command.Choice(it.label, it.wire) }),
        OptionData(OptionType.BOOLEAN, "new_poem", "Start a new poem with ~ before the prompt (default true)"),
        OptionData(OptionType.BOOLEAN, "full", "Show all generated characters instead of stopping at one poem (default false)"),
        OptionData(OptionType.BOOLEAN, "ephemeral", "Only show the reply to you (default false)"),
    )

internal val statsCommand: SlashCommandData = Commands.slash("daughter-stats", "Show token usage stats and top users")
    .setIntegrationTypes(IntegrationType.GUILD_INSTALL, IntegrationType.USER_INSTALL)
    .setContexts(InteractionContextType.ALL)
    .addOptions(
        OptionData(OptionType.BOOLEAN, "ephemeral", "Only show the stats to you (default false)"),
    )

internal val whitelistCommand: SlashCommandData = Commands.slash("daughter-whitelist", "Check or toggle the user whitelist (admin only)")
    .setIntegrationTypes(IntegrationType.GUILD_INSTALL, IntegrationType.USER_INSTALL)
    .setContexts(InteractionContextType.ALL)
    .addOptions(
        OptionData(OptionType.BOOLEAN, "enabled", "Turn the whitelist on or off (leave empty to check status)"),
    )

internal val allCommands: List<SlashCommandData> = listOf(command, statsCommand, whitelistCommand)

/** Strips ISO control characters and Unicode BiDi override/isolate controls that can spoof UI text. */
internal fun sanitizeText(text: String, allowNewlines: Boolean): String = buildString(text.length) {
    for (ch in text) {
        if (allowNewlines && ch == '\n') {
            append('\n')
            continue
        }
        if (ch.isISOControl() || isBidiControl(ch)) continue
        append(ch)
    }
}

private fun isBidiControl(ch: Char): Boolean {
    val code = ch.code
    return code == 0x061C || code == 0x200E || code == 0x200F ||
        code in 0x202A..0x202E || code in 0x2066..0x2069
}

internal fun countInputTokens(opening: String, newPoem: Boolean): Int {
    val prepared = (if (newPoem && !opening.startsWith("~")) "~$opening" else opening).ifEmpty { "~" }
    return prepared.codePointCount(0, prepared.length)
}

internal fun render(request: PoemRequest, poem: BilingualPoem): MessageEmbed {
    val cleanTitle = sanitizeText(request.prompt, allowNewlines = false).trim()
        .ifEmpty { null }
        ?.let(MarkdownSanitizer::escape)
        ?.take(MessageEmbed.TITLE_MAX_LENGTH)

    val safeChinese = MarkdownSanitizer.escape(sanitizeText(poem.chinese, allowNewlines = true)).trim()
    val safeEnglish = MarkdownSanitizer.escape(sanitizeText(poem.english, allowNewlines = true)).trim()
    val body = when (request.language) {
        LanguageMode.CHINESE -> safeChinese
        LanguageMode.ENGLISH -> safeEnglish
        LanguageMode.BOTH -> listOf(safeChinese, safeEnglish).filter { it.isNotEmpty() }.joinToString("\n\n")
    }.ifEmpty { "…" }.take(MessageEmbed.DESCRIPTION_MAX_LENGTH)

    val footerParts = mutableListOf("seed ${poem.seed}")
    if (request.temperature != 0.85) footerParts += String.format(Locale.US, "temp %.2f", request.temperature)
    if (request.length != 80) footerParts += "len ${request.length}"
    if (!request.newPoem) footerParts += "continuation"
    if (request.full) footerParts += "full"
    if (poem.unknown.isNotEmpty()) {
        val safeUnknown = sanitizeText(poem.unknown.joinToString(" "), allowNewlines = false)
        if (safeUnknown.isNotEmpty()) footerParts += "could not read $safeUnknown"
    }

    return EmbedBuilder()
        .setColor(0xA43B2C)
        .setTitle(cleanTitle)
        .setDescription(body)
        .setFooter(footerParts.joinToString(" · ").take(MessageEmbed.TEXT_MAX_LENGTH))
        .build()
}

/** Backwards-compatible helper for rendering a default bilingual poem. */
internal fun render(prompt: String, poem: BilingualPoem): MessageEmbed =
    render(PoemRequest(prompt = prompt), poem)

internal data class UserUsage(
    val userId: Long,
    val requests: Long,
    val tokensIn: Long,
    val tokensOut: Long,
    val maxSingleIn: Int,
    val maxSingleOut: Int,
) {
    val totalTokens: Long get() = tokensIn + tokensOut
}

internal data class StatsSnapshot(
    val totalRequests: Long,
    val totalTokensIn: Long,
    val totalTokensOut: Long,
    val maxSingleIn: Int,
    val maxSingleInUser: Long?,
    val maxSingleOut: Int,
    val maxSingleOutUser: Long?,
    val topByIn: List<UserUsage>,
    val topByOut: List<UserUsage>,
    val trackedUsers: Int,
)

/**
 * Thread-safe, memory-bounded token usage tracker.
 *
 * Caps tracked user entries to [maxTrackedUsers]; when full, evicts the lowest-total-tokens entry
 * so top users cannot be pushed out by low-volume spam from random IDs.
 */
internal class UsageStats(private val maxTrackedUsers: Int = 4096) {
    private class MutableUserUsage(val userId: Long) {
        var requests: Long = 0L
        var tokensIn: Long = 0L
        var tokensOut: Long = 0L
        var maxSingleIn: Int = 0
        var maxSingleOut: Int = 0
        fun toImmutable() = UserUsage(userId, requests, tokensIn, tokensOut, maxSingleIn, maxSingleOut)
    }

    private val users = HashMap<Long, MutableUserUsage>(64)
    private var totalRequests: Long = 0L
    private var totalTokensIn: Long = 0L
    private var totalTokensOut: Long = 0L
    private var maxSingleIn: Int = 0
    private var maxSingleInUser: Long? = null
    private var maxSingleOut: Int = 0
    private var maxSingleOutUser: Long? = null

    @Synchronized
    fun record(userId: Long, tokensIn: Int, tokensOut: Int) {
        val safeIn = tokensIn.coerceAtLeast(0)
        val safeOut = tokensOut.coerceAtLeast(0)
        totalRequests++
        totalTokensIn += safeIn
        totalTokensOut += safeOut
        if (safeIn > maxSingleIn) {
            maxSingleIn = safeIn
            maxSingleInUser = userId
        }
        if (safeOut > maxSingleOut) {
            maxSingleOut = safeOut
            maxSingleOutUser = userId
        }

        val entry = users[userId] ?: run {
            if (users.size >= maxTrackedUsers) {
                val victim = users.values.minByOrNull { it.tokensIn + it.tokensOut }
                if (victim != null) users.remove(victim.userId)
            }
            MutableUserUsage(userId).also { users[userId] = it }
        }
        entry.requests++
        entry.tokensIn += safeIn
        entry.tokensOut += safeOut
        if (safeIn > entry.maxSingleIn) entry.maxSingleIn = safeIn
        if (safeOut > entry.maxSingleOut) entry.maxSingleOut = safeOut
    }

    @Synchronized
    fun snapshot(topN: Int = 5): StatsSnapshot {
        val all = users.values.map { it.toImmutable() }
        val topIn = all.sortedWith(compareByDescending<UserUsage> { it.tokensIn }.thenByDescending { it.requests })
            .take(topN)
        val topOut = all.sortedWith(compareByDescending<UserUsage> { it.tokensOut }.thenByDescending { it.requests })
            .take(topN)
        return StatsSnapshot(
            totalRequests = totalRequests,
            totalTokensIn = totalTokensIn,
            totalTokensOut = totalTokensOut,
            maxSingleIn = maxSingleIn,
            maxSingleInUser = maxSingleInUser,
            maxSingleOut = maxSingleOut,
            maxSingleOutUser = maxSingleOutUser,
            topByIn = topIn,
            topByOut = topOut,
            trackedUsers = users.size,
        )
    }
}

internal fun renderStats(snapshot: StatsSnapshot, whitelistEnabled: Boolean): MessageEmbed {
    val builder = EmbedBuilder()
        .setColor(0xA43B2C)
        .setTitle("Daughter Token Stats")

    if (snapshot.totalRequests == 0L) {
        builder.setDescription("No poems generated yet since startup.")
    } else {
        val totalAll = snapshot.totalTokensIn + snapshot.totalTokensOut
        val summary = buildString {
            append("**Poems:** %,d\n".format(Locale.US, snapshot.totalRequests))
            append("**Total tokens:** %,d (`%,d` in / `%,d` out)\n".format(
                Locale.US, totalAll, snapshot.totalTokensIn, snapshot.totalTokensOut,
            ))
            val inHolder = snapshot.maxSingleInUser?.let { " (<@$it>)" }.orEmpty()
            val outHolder = snapshot.maxSingleOutUser?.let { " (<@$it>)" }.orEmpty()
            append("**Peak single call:** `%,d` in%s · `%,d` out%s".format(
                Locale.US, snapshot.maxSingleIn, inHolder, snapshot.maxSingleOut, outHolder,
            ))
        }
        builder.setDescription(summary.take(MessageEmbed.DESCRIPTION_MAX_LENGTH))

        if (snapshot.topByIn.isNotEmpty()) {
            val inBoard = snapshot.topByIn.mapIndexed { idx, u ->
                "${idx + 1}. <@${u.userId}> — **%,d** tok in (max `%,d`, %,d poems)".format(
                    Locale.US, u.tokensIn, u.maxSingleIn, u.requests,
                )
            }.joinToString("\n")
            builder.addField("Most Tokens In", inBoard.take(MessageEmbed.VALUE_MAX_LENGTH), false)
        }
        if (snapshot.topByOut.isNotEmpty()) {
            val outBoard = snapshot.topByOut.mapIndexed { idx, u ->
                "${idx + 1}. <@${u.userId}> — **%,d** tok out (max `%,d`, %,d poems)".format(
                    Locale.US, u.tokensOut, u.maxSingleOut, u.requests,
                )
            }.joinToString("\n")
            builder.addField("Most Tokens Out", outBoard.take(MessageEmbed.VALUE_MAX_LENGTH), false)
        }
    }

    val wl = if (whitelistEnabled) "ON" else "OFF"
    builder.setFooter("whitelist: $wl · tracked users: ${snapshot.trackedUsers}".take(MessageEmbed.TEXT_MAX_LENGTH))
    return builder.build()
}

/** Bounded per-user cooldown rate limiter safe against unbounded user-ID memory growth. */
internal class RateLimiter(
    private val cooldownNanos: Long,
    private val maxTrackedUsers: Int = 4096,
    private val clock: () -> Long = System::nanoTime,
) {
    private val lastSeen = object : LinkedHashMap<Long, Long>(256, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<Long, Long>): Boolean =
            size > maxTrackedUsers
    }

    /** Returns `0L` if allowed, or remaining cooldown milliseconds (`> 0`) if rate-limited. */
    @Synchronized
    fun checkAndRecord(userId: Long): Long {
        if (cooldownNanos <= 0L) return 0L
        val now = clock()
        val prev = lastSeen[userId]
        if (prev != null) {
            val elapsed = now - prev
            if (elapsed < cooldownNanos) {
                return ((cooldownNanos - elapsed) + 999_999L) / 1_000_000L
            }
        }
        lastSeen[userId] = now
        return 0L
    }
}

/** Bounded LRU store for stateless-feeling Reroll buttons (strictly capped in size and TTL). */
internal class RerollStore(
    private val maxEntries: Int = 256,
    private val ttlNanos: Long = TimeUnit.MINUTES.toNanos(15),
    private val clock: () -> Long = System::nanoTime,
) {
    private data class Entry(val ownerId: Long, val request: PoemRequest, val expiresAt: Long)

    private val rng = SecureRandom()
    private val entries = object : LinkedHashMap<String, Entry>(64, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, Entry>): Boolean =
            size > maxEntries
    }

    @Synchronized
    fun put(ownerId: Long, request: PoemRequest): String {
        val id = java.lang.Long.toUnsignedString(rng.nextLong(), 36)
        entries[id] = Entry(ownerId, request.copy(seed = null), clock() + ttlNanos)
        return id
    }

    @Synchronized
    fun get(id: String, requesterId: Long): Pair<PoemRequest?, Boolean> {
        val entry = entries[id] ?: return null to false
        if (clock() > entry.expiresAt) {
            entries.remove(id)
            return null to false
        }
        if (entry.ownerId != requesterId) return null to true
        return entry.request to false
    }
}

private const val REROLL_PREFIX = "daughter:reroll:"

private class Bot(
    private val config: Config,
    private val daughter: BilingualDaughter,
) : ListenerAdapter() {
    // Single-core friendly worker with a short bounded queue.
    private val worker = ThreadPoolExecutor(1, 1, 0, TimeUnit.SECONDS, ArrayBlockingQueue(20))
    private val rateLimiter = RateLimiter(TimeUnit.SECONDS.toNanos(config.userCooldownSeconds))
    private val rerolls = RerollStore()
    private val stats = UsageStats()
    private val whitelistEnabled = AtomicBoolean(config.whitelistEnabled)
    private val rng = SecureRandom()

    fun shutdown() {
        worker.shutdownNow()
    }

    private fun isAllowed(userId: Long): Boolean = config.isAllowed(userId, whitelistEnabled.get())

    override fun onSlashCommandInteraction(event: SlashCommandInteractionEvent) {
        when (event.name) {
            command.name -> handleDaughter(event)
            statsCommand.name -> handleStats(event)
            whitelistCommand.name -> handleWhitelist(event)
        }
    }

    private fun handleDaughter(event: SlashCommandInteractionEvent) {
        val userId = event.user.idLong
        if (!isAllowed(userId)) {
            log.info("Refused user {}", event.user.id)
            event.reply("Sorry, you are not on this bot's list.")
                .setAllowedMentions(emptyList())
                .setEphemeral(true).queue()
            return
        }

        val request = try {
            PoemRequest(
                prompt = event.getOption("prompt")?.asString.orEmpty(),
                length = event.getOption("length")?.asInt ?: 80,
                temperature = event.getOption("temperature")?.asDouble ?: 0.85,
                seed = event.getOption("seed")?.asLong,
                newPoem = event.getOption("new_poem")?.asBoolean ?: true,
                language = LanguageMode.parse(event.getOption("language")?.asString),
                full = event.getOption("full")?.asBoolean ?: false,
                ephemeral = event.getOption("ephemeral")?.asBoolean ?: false,
            ).validated()
        } catch (e: IllegalArgumentException) {
            event.reply(e.message ?: "Invalid option.")
                .setAllowedMentions(emptyList())
                .setEphemeral(true).queue()
            return
        }

        val waitMs = rateLimiter.checkAndRecord(userId)
        if (waitMs > 0L) {
            val secs = String.format(Locale.US, "%.1f", waitMs / 1000.0)
            event.reply("Please wait ${secs}s before requesting another poem.")
                .setAllowedMentions(emptyList())
                .setEphemeral(true).queue()
            return
        }

        event.deferReply(request.ephemeral).queue()
        try {
            worker.execute { sendPoem(event.hook, userId, request) }
        } catch (_: RejectedExecutionException) {
            event.hook.sendMessage("Too many poems at once. Try again in a moment.")
                .setAllowedMentions(emptyList())
                .setEphemeral(true)
                .queue()
        }
    }

    private fun handleStats(event: SlashCommandInteractionEvent) {
        val userId = event.user.idLong
        if (!isAllowed(userId)) {
            event.reply("Sorry, you are not on this bot's list.")
                .setAllowedMentions(emptyList())
                .setEphemeral(true).queue()
            return
        }
        val waitMs = rateLimiter.checkAndRecord(userId)
        if (waitMs > 0L) {
            val secs = String.format(Locale.US, "%.1f", waitMs / 1000.0)
            event.reply("Please wait ${secs}s before checking stats.")
                .setAllowedMentions(emptyList())
                .setEphemeral(true).queue()
            return
        }
        val ephemeral = event.getOption("ephemeral")?.asBoolean ?: false
        val embed = renderStats(stats.snapshot(), whitelistEnabled.get())
        event.replyEmbeds(embed).setAllowedMentions(emptyList()).setEphemeral(ephemeral).queue()
    }

    private fun handleWhitelist(event: SlashCommandInteractionEvent) {
        val userId = event.user.idLong
        if (!config.isAdmin(userId)) {
            log.info("Refused whitelist command from non-admin {}", event.user.id)
            event.reply("Only bot admins can view or toggle the whitelist.")
                .setAllowedMentions(emptyList())
                .setEphemeral(true).queue()
            return
        }
        val requested = event.getOption("enabled")?.asBoolean
        if (requested == null) {
            val status = if (whitelistEnabled.get()) "ENABLED" else "DISABLED (open access)"
            event.reply(
                "User whitelist is currently **$status** (${config.allowedUsers.size} whitelisted, ${config.adminUsers.size} admin(s)).",
            )
                .setAllowedMentions(emptyList())
                .setEphemeral(true).queue()
            return
        }
        whitelistEnabled.set(requested)
        val status = if (requested) "ENABLED" else "DISABLED (open access)"
        log.info("Admin {} set user whitelist to {}", event.user.id, status)
        event.reply("User whitelist is now **$status**.")
            .setAllowedMentions(emptyList())
            .setEphemeral(true).queue()
    }

    override fun onButtonInteraction(event: ButtonInteractionEvent) {
        val cid = event.componentId
        if (!cid.startsWith(REROLL_PREFIX)) return
        val userId = event.user.idLong
        if (!isAllowed(userId)) {
            event.reply("Sorry, you are not on this bot's list.")
                .setAllowedMentions(emptyList())
                .setEphemeral(true).queue()
            return
        }

        val key = cid.removePrefix(REROLL_PREFIX)
        val (request, wrongOwner) = rerolls.get(key, userId)
        if (wrongOwner) {
            event.reply("Only the person who requested this poem can reroll it. Use `/daughter` to write your own!")
                .setAllowedMentions(emptyList())
                .setEphemeral(true)
                .queue()
            return
        }
        if (request == null) {
            event.reply("That reroll button has expired. Run `/daughter` again!")
                .setAllowedMentions(emptyList())
                .setEphemeral(true).queue()
            return
        }

        val waitMs = rateLimiter.checkAndRecord(userId)
        if (waitMs > 0L) {
            val secs = String.format(Locale.US, "%.1f", waitMs / 1000.0)
            event.reply("Please wait ${secs}s before rerolling.")
                .setAllowedMentions(emptyList())
                .setEphemeral(true).queue()
            return
        }

        event.deferReply(request.ephemeral).queue()
        try {
            worker.execute { sendPoem(event.hook, userId, request) }
        } catch (_: RejectedExecutionException) {
            event.hook.sendMessage("Too many poems at once. Try again in a moment.")
                .setAllowedMentions(emptyList())
                .setEphemeral(true)
                .queue()
        }
    }

    private fun sendPoem(hook: net.dv8tion.jda.api.interactions.InteractionHook, userId: Long, request: PoemRequest) {
        val seed = request.seed ?: (rng.nextInt().toLong() and 0xFFFFFFFFL)
        try {
            val poem = daughter.generate(
                prompt = request.prompt,
                length = request.length,
                temperature = request.temperature,
                seed = seed,
                newPoem = request.newPoem,
                full = request.full,
                translateOutput = request.language != LanguageMode.CHINESE,
            )
            val tokIn = countInputTokens(poem.opening, request.newPoem)
            val tokOut = poem.generatedTokens.takeIf { it >= 0 } ?: request.length
            stats.record(userId, tokIn, tokOut)

            val rerollId = rerolls.put(userId, request)
            hook.sendMessageEmbeds(render(request, poem))
                .setAllowedMentions(emptyList())
                .addComponents(ActionRow.of(Button.secondary("$REROLL_PREFIX$rerollId", "Reroll")))
                .queue()
        } catch (e: Exception) {
            log.error("Could not write a poem", e)
            hook.sendMessage("Something went wrong writing that poem.")
                .setAllowedMentions(emptyList())
                .setEphemeral(true).queue()
        }
    }
}

fun main() {
    val config = try {
        Config.from(System.getenv())
    } catch (e: IllegalArgumentException) {
        log.error(e.message)
        exitProcess(1)
    }
    val translator = Translator(config.translation)
    translator.start()
    val bot = Bot(config, BilingualDaughter(Daughter.load(config.daughterModel), translator))
    val jda = try {
        JDABuilder.createLight(config.token, emptyList()).addEventListeners(bot).build().awaitReady()
    } catch (_: InvalidTokenException) {
        bot.shutdown()
        translator.close()
        log.error("Discord rejected DISCORD_TOKEN")
        exitProcess(1)
    }
    Runtime.getRuntime().addShutdownHook(Thread {
        jda.shutdown()
        bot.shutdown()
        translator.close()
    })
    jda.updateCommands().addCommands(allCommands).complete()
    val wl = if (config.whitelistEnabled) "ON (${config.allowedUsers.size} allowed)" else "OFF (open access)"
    log.info(
        "Ready as {}, whitelist {}, {} admin(s), cooldown {}s",
        jda.selfUser.name, wl, config.adminUsers.size, config.userCooldownSeconds,
    )
    log.info(
        "Install (user): https://discord.com/oauth2/authorize?client_id={}&integration_type=1&scope=applications.commands",
        jda.selfUser.applicationId,
    )
    log.info(
        "Install (server): https://discord.com/oauth2/authorize?client_id={}&integration_type=0&scope=applications.commands",
        jda.selfUser.applicationId,
    )
}
