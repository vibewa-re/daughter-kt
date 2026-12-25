package daughter.discord

import daughter.ModelDownloader
import java.nio.file.Path

/** Settings, read from environment variables. */
internal class Config(
    val token: String,
    val allowedUsers: Set<Long>,
    val adminUsers: Set<Long>,
    val whitelistEnabled: Boolean,
    val userCooldownSeconds: Long,
    val daughterModel: Path,
    val translation: Path,
) {
    fun isAdmin(userId: Long): Boolean = userId in adminUsers

    fun isAllowed(userId: Long, whitelistOn: Boolean): Boolean =
        !whitelistOn || userId in allowedUsers || userId in adminUsers

    companion object {
        const val DEFAULT_COOLDOWN_SECONDS: Long = 3L
        const val MAX_COOLDOWN_SECONDS: Long = 3600L

        fun from(env: Map<String, String>): Config {
            val token = env["DISCORD_TOKEN"].orEmpty().trim()
            require(token.isNotEmpty()) { "DISCORD_TOKEN is not set" }

            val rawAllowed = env["ALLOWED_USERS"].orEmpty().trim()
            val rawWhitelist = env["WHITELIST_ENABLED"]?.trim()?.lowercase().orEmpty()
            val rawAdmins = env["ADMIN_USERS"]?.trim().orEmpty()

            val explicitWhitelist: Boolean? = when (rawWhitelist) {
                "" -> null
                "true", "1", "yes", "on" -> true
                "false", "0", "no", "off" -> false
                else -> throw IllegalArgumentException(
                    "WHITELIST_ENABLED must be true or false, not \"$rawWhitelist\"",
                )
            }

            val isStar = rawAllowed == "*"
            val allowedUsers: Set<Long> = if (rawAllowed.isEmpty() || isStar) {
                emptySet()
            } else {
                parseIdList(rawAllowed, "ALLOWED_USERS")
            }

            val adminUsers: Set<Long> = if (rawAdmins.isNotEmpty()) {
                parseIdList(rawAdmins, "ADMIN_USERS")
            } else {
                allowedUsers
            }

            val whitelistEnabled = explicitWhitelist ?: !isStar
            if (whitelistEnabled) {
                require(allowedUsers.isNotEmpty() || adminUsers.isNotEmpty()) {
                    "ALLOWED_USERS is empty while whitelist is enabled (set numeric Discord user IDs, '*' or WHITELIST_ENABLED=false)"
                }
            }

            val rawCooldown = env["USER_COOLDOWN_SECONDS"]?.trim().orEmpty()
            val cooldown = if (rawCooldown.isEmpty()) {
                DEFAULT_COOLDOWN_SECONDS
            } else {
                val parsed = requireNotNull(rawCooldown.toLongOrNull()) {
                    "USER_COOLDOWN_SECONDS must be a whole number of seconds, not \"$rawCooldown\""
                }
                require(parsed in 0..MAX_COOLDOWN_SECONDS) {
                    "USER_COOLDOWN_SECONDS must be 0 to $MAX_COOLDOWN_SECONDS"
                }
                parsed
            }

            val daughterDir = env["DAUGHTER_MODEL_DIR"]?.takeIf { it.isNotBlank() }?.let(Path::of)
                ?: ModelDownloader.defaultDaughterDir()
            val translationDir = env["TRANSLATION_DIR"]?.takeIf { it.isNotBlank() }?.let(Path::of)
                ?: ModelDownloader.defaultTranslationDir()
            return Config(token, allowedUsers, adminUsers, whitelistEnabled, cooldown, daughterDir, translationDir)
        }

        private fun parseIdList(raw: String, name: String): Set<Long> =
            raw.split(',', ' ').filter { it.isNotBlank() }.map {
                requireNotNull(it.trim().toLongOrNull()) {
                    "$name must be numeric Discord user IDs, not \"$it\""
                }
            }.toSet()
    }
}
