package dev.axon.shield
import android.content.Intent
import android.net.VpnService
import android.os.ParcelFileDescriptor
class AxonVpnService : VpnService() {
    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val builder = Builder().setSession("AxonShield").addAddress("100.100.1.2", 32).addRoute("100.64.0.0", 10).addDnsServer("100.100.1.1")
        val fd: ParcelFileDescriptor? = builder.establish()
        return START_STICKY
    }
}
