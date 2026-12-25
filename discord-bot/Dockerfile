# Build from the repository root: docker compose build
FROM eclipse-temurin:21-jdk AS build
WORKDIR /src
COPY gradlew settings.gradle.kts build.gradle.kts ./
COPY gradle gradle
COPY src/main src/main
COPY discord-bot/build.gradle.kts discord-bot/
COPY discord-bot/src/main discord-bot/src/main
RUN ./gradlew --no-daemon -q :installDist :discord-bot:installDist
# Pre-download and SHA-256-verify Daughter and Mozilla translation models at build time
# so the runtime container can stay completely read-only.
RUN /src/build/install/daughter/bin/daughter --download /models/daughter /models/translation

FROM eclipse-temurin:21-jre
RUN groupadd --system --gid 10001 daughter && useradd --system --uid 10001 --gid daughter daughter
COPY --from=build /models /app/models
COPY --from=build /src/discord-bot/build/install/discord-bot /app
ENV DAUGHTER_MODEL_DIR=/app/models/daughter TRANSLATION_DIR=/app/models/translation JAVA_OPTS="-Xmx512m -Dfile.encoding=UTF-8"
USER daughter
WORKDIR /app
ENTRYPOINT ["/app/bin/discord-bot"]
