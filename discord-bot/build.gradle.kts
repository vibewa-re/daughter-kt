plugins {
    kotlin("jvm")
    application
}

repositories { mavenCentral() }

dependencies {
    implementation(project(":"))
    implementation("net.dv8tion:JDA:6.8.0") {
        exclude(module = "opus-java") // voice only
        exclude(module = "tink")
    }
    runtimeOnly("org.slf4j:slf4j-simple:2.0.20")
    testImplementation(kotlin("test"))
}

application { mainClass = "daughter.discord.BotKt" }

tasks.test { useJUnitPlatform() }
