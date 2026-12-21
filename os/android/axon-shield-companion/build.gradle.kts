plugins { id("com.android.application") version "8.5.2"; kotlin("android") version "1.9.24" }
android { namespace="dev.axon.shield"; compileSdk=34; defaultConfig { applicationId="dev.axon.shield"; minSdk=26; targetSdk=34 } }
dependencies { implementation("androidx.core:core-ktx:1.13.1") }
