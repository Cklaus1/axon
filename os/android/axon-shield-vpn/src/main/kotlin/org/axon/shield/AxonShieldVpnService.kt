package org.axon.shield

import android.content.Intent
import android.net.VpnService
import android.os.ParcelFileDescriptor
import android.util.Log
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.DataInputStream
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Always-on Android shield: establishes a local TUN, inspects IPv4/UDP DNS
 * queries and TCP/443 TLS ClientHello SNI values in pure Kotlin, answers
 * sinkholed domains locally with NXDOMAIN, and forwards telemetry as
 * `axon.shield.endpoint_event/1` JSON to the configured coordinator.
 *
 * The coordinator endpoint is supplied at runtime via the
 * `org.axon.shield.COORDINATOR_URL` intent extra (e.g. a Tailscale/Mesh
 * address); no endpoint or credential is baked into the scaffold.
 */
class AxonShieldVpnService : VpnService() {

    private var tunnel: ParcelFileDescriptor? = null
    private var worker: Thread? = null
    @Volatile private var running = false
    private var coordinatorUrl: String? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        coordinatorUrl = intent?.getStringExtra(COORDINATOR_URL_EXTRA)
        if (running) return START_STICKY
        running = true
        worker = Thread(::runTunnel, "AxonShieldVpn").apply { isDaemon = true; start() }
        return START_STICKY
    }

    override fun onDestroy() {
        running = false
        worker?.interrupt()
        tunnel?.close()
        tunnel = null
        super.onDestroy()
    }

    private fun runTunnel() {
        try {
            val builder = Builder()
                .setSession("Axon Shield")
                .addAddress(TUN_ADDRESS, TUN_PREFIX)
                .addDnsServer(DNS_ADDRESS)
                .addRoute("0.0.0.0", 0)
                .setMtu(1500)
                .setBlocking(true)
            tunnel = builder.establish() ?: return
            val input = BufferedInputStream(FileInputStream(tunnel!!.fileDescriptor))
            val output = BufferedOutputStream(FileOutputStream(tunnel!!.fileDescriptor))
            val packet = ByteArray(65535)
            while (running) {
                val length = input.read(packet)
                if (length <= 0) continue
                val handled = inspect(packet, length, output)
                if (!handled) output.write(packet, 0, length)
                output.flush()
            }
        } catch (e: IOException) {
            Log.w(TAG, "TUN loop ended", e)
        } finally {
            running = false
        }
    }

    /** Returns true when the packet was answered locally (sinkholed). */
    private fun inspect(packet: ByteArray, length: Int, output: BufferedOutputStream): Boolean {
        val header = parseIpv4(packet, length) ?: return false
        return when (header.protocol) {
            PROTOCOL_UDP -> inspectDns(header, packet, length, output)
            PROTOCOL_TCP -> inspectTls(header, packet, length)
            else -> false
        }
    }

    private data class IpHeader(
        val src: ByteArray, val dst: ByteArray, val protocol: Int,
        val payloadOffset: Int, val payloadLength: Int,
    )

    private fun parseIpv4(packet: ByteArray, length: Int): IpHeader? {
        if (length < 20 || packet[0].toInt() ushr 4 != 4) return null
        val headerLength = (packet[0].toInt() and 0x0f) * 4
        if (headerLength < 20 || length < headerLength) return null
        val totalLength = u16(packet, 2)
        if (totalLength < headerLength || totalLength > length) return null
        return IpHeader(
            src = packet.copyOfRange(12, 16),
            dst = packet.copyOfRange(16, 20),
            protocol = packet[9].toInt() and 0xff,
            payloadOffset = headerLength,
            payloadLength = totalLength - headerLength,
        )
    }

    private fun inspectDns(
        header: IpHeader, packet: ByteArray, length: Int, output: BufferedOutputStream,
    ): Boolean {
        val off = header.payloadOffset
        if (header.payloadLength < 8 || off + 8 > length) return false
        val srcPort = u16(packet, off)
        val dstPort = u16(packet, off + 2)
        if (dstPort != DNS_PORT) return false
        val dnsOff = off + 8
        val dnsLength = header.payloadLength - 8
        val domain = parseDnsQName(packet, dnsOff, dnsLength) ?: return false
        emitTelemetry("dns_query", domain, srcPort)
        if (!isSinkholed(domain)) return false
        output.write(buildNxdomainResponse(packet, dnsOff, dnsLength, srcPort))
        output.flush()
        return true
    }

    private fun parseDnsQName(packet: ByteArray, dnsOff: Int, dnsLength: Int): String? {
        var pos = dnsOff + 12 // skip header
        val end = dnsOff + dnsLength
        val labels = mutableListOf<String>()
        while (pos < end) {
            val len = packet[pos].toInt() and 0xff
            if (len == 0) return if (labels.isEmpty()) null else labels.joinToString(".")
            if (len and 0xc0 != 0 || pos + 1 + len > end) return null // no compression in queries
            labels += String(packet, pos + 1, len, Charsets.US_ASCII)
            pos += 1 + len
        }
        return null
    }

    private fun buildNxdomainResponse(
        query: ByteArray, dnsOff: Int, dnsLength: Int, srcPort: Int,
    ): ByteArray {
        val response = ByteArray(12 + dnsLength - 12 + 0) // header + question section
        // Copy the question section verbatim from the query.
        val questionLength = dnsLength - 12
        System.arraycopy(query, dnsOff, response, 0, 12 + questionLength)
        // Flags: QR=1, RD=1, RA=1, RCODE=3 (NXDOMAIN); QDCOUNT=1, ANCOUNT=0.
        response[2] = 0x81.toByte()
        response[3] = 0x83.toByte()
        response[6] = 0x00; response[7] = 0x01
        response[8] = 0x00; response[9] = 0x00
        response[10] = 0x00; response[11] = 0x00
        // Wrap in a UDP/IP header addressed back to the querier.
        val udpLength = 8 + response.size
        val ipLength = 20 + udpLength
        val packet = ByteArray(ipLength)
        packet[0] = 0x45.toByte()
        packet[2] = (ipLength ushr 8).toByte(); packet[3] = ipLength.toByte()
        packet[8] = 64; packet[9] = PROTOCOL_UDP.toByte()
        // Swap source/destination addresses.
        System.arraycopy(query, 16, packet, 12, 4)
        System.arraycopy(query, 12, packet, 16, 4)
        packet[20] = (DNS_PORT ushr 8).toByte(); packet[21] = DNS_PORT.toByte()
        packet[22] = (srcPort ushr 8).toByte(); packet[23] = srcPort.toByte()
        packet[24] = (udpLength ushr 8).toByte(); packet[25] = udpLength.toByte()
        System.arraycopy(response, 0, packet, 28, response.size)
        return packet
    }

    private fun inspectTls(header: IpHeader, packet: ByteArray, length: Int): Boolean {
        val off = header.payloadOffset
        if (header.payloadLength < 20 || off + 20 > length) return false
        val dstPort = u16(packet, off + 2)
        if (dstPort != HTTPS_PORT) return false
        val tcpHeaderLength = (packet[off + 12].toInt() ushr 4) * 4
        val payloadOff = off + tcpHeaderLength
        if (payloadOff >= length) return false
        val sni = parseClientHelloSni(packet, payloadOff, length - payloadOff) ?: return false
        emitTelemetry("tls_sni", sni, dstPort)
        // Sinkholed TLS is dropped (no local answer exists for TCP); the
        // coordinator receives the telemetry and can contain the peer.
        return isSinkholed(sni)
    }

    private fun parseClientHelloSni(packet: ByteArray, off: Int, length: Int): String? {
        if (length < 5 || packet[off] != 0x16.toByte()) return null // TLS handshake
        if (off + 5 + 5 > off + length) return null
        var pos = off + 5
        if (packet[pos] != 0x01.toByte()) return null // ClientHello
        pos += 4 // handshake type + 3-byte length
        if (pos + 34 > off + length) return null
        pos += 34 // version, random
        if (pos + 2 > off + length) return null
        pos += 2 + u16(packet, pos) // session id
        if (pos + 2 > off + length) return null
        pos += 2 + u16(packet, pos) // cipher suites
        if (pos + 1 > off + length) return null
        pos += 1 + (packet[pos].toInt() and 0xff) // compression methods
        if (pos + 2 > off + length) return null
        val extensionsEnd = pos + 2 + u16(packet, pos)
        pos += 2
        while (pos + 4 <= extensionsEnd && pos + 4 <= off + length) {
            val type = u16(packet, pos)
            val extLength = u16(packet, pos + 2)
            val dataStart = pos + 4
            if (dataStart + extLength > off + length) return null
            if (type == SNI_EXTENSION_TYPE) {
                return parseServerNameList(packet, dataStart, extLength)
            }
            pos = dataStart + extLength
        }
        return null
    }

    private fun parseServerNameList(packet: ByteArray, off: Int, length: Int): String? {
        if (length < 2) return null
        var pos = off + 2
        val end = off + length
        while (pos + 3 <= end) {
            val nameType = packet[pos].toInt() and 0xff
            val nameLength = u16(packet, pos + 1)
            if (pos + 3 + nameLength > end) return null
            if (nameType == 0) return String(packet, pos + 3, nameLength, Charsets.US_ASCII)
            pos += 3 + nameLength
        }
        return null
    }

    private fun isSinkholed(domain: String): Boolean {
        val normalized = domain.trimEnd('.').lowercase()
        return SINKHOLED_DOMAINS.any { normalized == it || normalized.endsWith(".$it") }
    }

    private fun emitTelemetry(kind: String, value: String, port: Int) {
        val url = coordinatorUrl ?: return
        Thread {
            try {
                val json = buildString {
                    append("{\"schema\":\"axon.shield.endpoint_event/1\",")
                    append("\"peer_id\":\"android-vpn\",")
                    append("\"os\":\"android_vpn_service\",")
                    append("\"pid\":").append(android.os.Process.myPid()).append(',')
                    append("\"ts_ms\":").append(System.currentTimeMillis()).append(',')
                    append("\"kind\":{")
                    if (kind == "dns_query") {
                        append("\"kind\":\"dns_query\",\"domain\":\"").append(jsonEscape(value)).append("\"")
                    } else {
                        append("\"kind\":\"tls_sni\",\"sni\":\"").append(jsonEscape(value))
                            .append("\",\"dst_port\":").append(port)
                    }
                    append("}}")
                }
                val connection = URL(url).openConnection() as HttpURLConnection
                try {
                    connection.requestMethod = "POST"
                    connection.setRequestProperty("Content-Type", "application/json")
                    connection.doOutput = true
                    connection.outputStream.use { it.write(json.toByteArray(Charsets.UTF_8)) }
                    connection.responseCode // drain; coordinator verdicts arrive via push
                } finally {
                    connection.disconnect()
                }
            } catch (e: IOException) {
                Log.w(TAG, "telemetry emit failed", e)
            }
        }.start()
    }

    private fun jsonEscape(value: String): String =
        value.replace("\\", "\\\\").replace("\"", "\\\"")

    private fun u16(packet: ByteArray, off: Int): Int =
        ((packet[off].toInt() and 0xff) shl 8) or (packet[off + 1].toInt() and 0xff)

    companion object {
        private const val TAG = "AxonShieldVpn"
        const val COORDINATOR_URL_EXTRA = "org.axon.shield.COORDINATOR_URL"
        private const val TUN_ADDRESS = "10.215.173.1"
        private const val TUN_PREFIX = 32
        private const val DNS_ADDRESS = "10.215.173.2"
        private const val DNS_PORT = 53
        private const val HTTPS_PORT = 443
        private const val PROTOCOL_UDP = 17
        private const val PROTOCOL_TCP = 6
        private const val SNI_EXTENSION_TYPE = 0

        // Mirrors the default AiDnsSinkhole blocklist in crates/axon-os.
        private val SINKHOLED_DOMAINS = setOf(
            "malware-c2.example",
            "doubleclick.net",
            "pegasus-c2.invalid",
            "spyware-beacon.invalid",
            "telemetry.bad-ad.invalid",
        )
    }
}
