package dev.axon.shield
object MvtScanner {
    val IOCS = listOf("pegasus", "predator", "graphite", "com.apple.springboard", "mvt")
    fun scan(text: String): List<String> = IOCS.filter { text.contains(it, ignoreCase = true) }
}
