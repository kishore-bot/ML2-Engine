// Packs the library from build.sh and the Kotlin connector into an AAR for Maven Central.
import com.vanniktech.maven.publish.AndroidSingleVariantLibrary
import com.vanniktech.maven.publish.JavadocJar
import com.vanniktech.maven.publish.SourcesJar
import javax.inject.Inject

plugins {
    id("com.android.library") version "9.5.2"
    id("com.vanniktech.maven.publish") version "0.37.0"
}

val repository = layout.projectDirectory.dir("../..")
val nativeLibrary = repository.file(
    providers.gradleProperty("ml2Library").orElse("target/connector/libml2_jni.so").get()
)

abstract class PackFiles @Inject constructor(private val files: FileSystemOperations) : DefaultTask() {
    @get:InputFiles @get:PathSensitive(PathSensitivity.NAME_ONLY)
    abstract val sources: ConfigurableFileCollection

    @get:Input
    abstract val folder: Property<String>

    @get:OutputDirectory
    abstract val output: DirectoryProperty

    @TaskAction
    fun pack() {
        sources.forEach { check(it.isFile) { "$it is missing. Run native/android/build.sh first." } }
        files.sync {
            from(sources)
            into(output.dir(folder))
        }
    }
}

val packLibrary = tasks.register<PackFiles>("packLibrary") {
    sources.from(nativeLibrary)
    folder = "arm64-v8a"
}
// Only the connector: tests/ is a separate JVM check.
val packConnector = tasks.register<PackFiles>("packConnector") {
    sources.from("Ml2Model.kt")
    folder = "dev/ml2"
}
val packNotices = tasks.register<PackFiles>("packNotices") {
    sources.from(repository.file("LICENSE"), repository.file("THIRD_PARTY_NOTICES.md"))
    folder = "META-INF/ml2"
}

android {
    namespace = "dev.ml2"
    compileSdk {
        version = release(37) { minorApiLevel = 2 }
    }
    defaultConfig {
        minSdk = 30
        consumerProguardFiles("consumer-rules.pro")
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    // build.sh has already stripped the library.
    packaging { jniLibs.keepDebugSymbols += "**/*.so" }
}

androidComponents.onVariants { variant ->
    variant.sources.kotlin?.addGeneratedSourceDirectory(packConnector, PackFiles::output)
    variant.sources.jniLibs?.addGeneratedSourceDirectory(packLibrary, PackFiles::output)
    variant.sources.resources?.addGeneratedSourceDirectory(packNotices, PackFiles::output)
}

mavenPublishing {
    configure(AndroidSingleVariantLibrary(JavadocJar.Empty(), SourcesJar.Sources(), "release"))
    // Uploads only. The release is confirmed by hand on central.sonatype.com.
    publishToMavenCentral()
    // Maven Central needs signatures; a local build without a key still works.
    if (providers.gradleProperty("signingInMemoryKey").isPresent) signAllPublications()
    coordinates("io.github.kishore-bot", "ml2", "0.2.0")
    pom {
        name = "ML2 Engine"
        description = "Runs GGUF language models on the CPU of ARM64 Android devices, with a Kotlin interface"
        url = "https://github.com/kishore-bot/ML2-Engine"
        licenses {
            license {
                name = "Apache-2.0"
                url = "https://www.apache.org/licenses/LICENSE-2.0"
            }
        }
        developers {
            developer {
                id = "kishore-bot"
                name = "kishore-bot"
                url = "https://github.com/kishore-bot"
            }
        }
        scm {
            url = "https://github.com/kishore-bot/ML2-Engine"
            connection = "scm:git:https://github.com/kishore-bot/ML2-Engine.git"
            developerConnection = "scm:git:ssh://git@github.com/kishore-bot/ML2-Engine.git"
        }
    }
}

publishing {
    repositories {
        maven {
            name = "Build"
            url = layout.buildDirectory.dir("maven").get().asFile.toURI()
        }
    }
}
