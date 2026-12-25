plugins {
    kotlin("jvm") version "2.5.0"
    `java-library`
    application
    `maven-publish`
}

group = "local.daughter"
version = "1.0.0"

repositories { mavenCentral() }

dependencies { testImplementation(kotlin("test")) }

kotlin { explicitApi() }

application { mainClass = "daughter.CliKt" }

tasks.test {
    useJUnitPlatform()
}

publishing {
    publications { create<MavenPublication>("library") { from(components["java"]) } }
}
