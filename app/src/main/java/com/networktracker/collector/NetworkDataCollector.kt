package com.networktracker.collector

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.os.Looper
import com.google.android.gms.location.FusedLocationProviderClient
import com.google.android.gms.location.LocationCallback
import com.google.android.gms.location.LocationRequest
import com.google.android.gms.location.LocationResult
import com.google.android.gms.location.LocationServices
import com.google.android.gms.location.Priority
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.net.TrafficStats
import android.os.Build
import android.os.SystemClock
import android.telephony.*
import androidx.annotation.RequiresApi
import androidx.core.content.ContextCompat
import com.networktracker.data.NetworkRecord
import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.sqrt

class NetworkDataCollector(private val context: Context) {

    private val tel       = context.getSystemService(Context.TELEPHONY_SERVICE)     as TelephonyManager
    private val lm        = context.getSystemService(Context.LOCATION_SERVICE)      as LocationManager
    private val sensorMgr = context.getSystemService(Context.SENSOR_SERVICE)        as SensorManager
    private val cm        = context.getSystemService(Context.CONNECTIVITY_SERVICE)  as ConnectivityManager

    // 수집 활동 태그 (세션 시작 전 MainActivity에서 설정)
    var activityTag: String = ""
    var collectTrigger: String = "periodic"   // 서비스가 collect() 호출 전에 설정

    // ── v1.1 확장: 외부 주입 값 ──────────────────────────────────────────────
    // Wi-Fi AP 핑거프린트 (지하 구간 사후 위치 복원용) — startSensors()에서 함께 시작
    private val wifiScanner = WifiScanner(context)
    // ActiveProbe 결과 — 서비스가 매 행 채워 넣음 (RTT, 지속 부하의 최근 1초 실측 속도)
    @Volatile var externalRttMs: Int? = null
    @Volatile var externalDlMbps: Double? = null
    @Volatile var externalUlMbps: Double? = null
    /** v1.5 1초 연속 속도 — 직전 1초 동안 페이싱 없이 받은 양 (Mbps). 매 행 그대로 기록한다. */
    @Volatile var externalSpeed1sMbps: Double? = null
    /** v1.6 행을 쓸 때 화면 켜짐 여부 — 서비스가 매 행 채워 넣음 */
    @Volatile var externalScreenOn: Boolean? = null
    // 속도 측정 결과 — "speedtest" 행 한 번에만 실린다. collect() 1회 소비 후 클리어
    @Volatile var pendingSpeedTest: ActiveProbe.SpeedTestResult? = null
    // 수동 역 태그 앵커 — collect() 1회 소비 후 클리어
    @Volatile var pendingAnchor: KakaoStationResolver.StationResult? = null
    // 직전 tick의 이웃셀 JSON과 그 측정 시각(elapsedRealtime) — 1초 버퍼가 비었을 때 pre-HO 이웃 리스트로 쓴다
    private var lastNeighborsJson = "[]"
    private var lastNeighborsAtMs = 0L

    // ── v1.4 셀 정보 1초 버퍼 ────────────────────────────────────────────────
    // 서비스가 1초마다 requestCellInfoUpdate를 부르고, 응답(과 CellInfoListener 알림)을 여기 담아 둔다.
    // collect()는 이것과 OS 캐시(allCellInfo) 중 더 새로 측정된 쪽을 쓴다 — v1.3까지는 tick 끝에 요청하고
    // 다음 tick에 캐시를 읽어서, 정기 행의 셀 정보가 늘 약 5초 묵어 있었다(cell_info_age_ms 중앙값 5001).
    private var freshCells: List<CellInfo>? = null
    // 서빙셀이 아직 lastCellId인 가장 최근 목록 — 핸드오버 행의 prev_neighbors_json (1초 안쪽의 pre-HO 스냅샷)
    private var preHoCells: List<CellInfo>? = null

    // ── v1.5 새 셀 정보가 올 때마다 행 쓰기 ──────────────────────────────────────
    // 폰이 준 셀 목록 중 마지막으로 행에 쓴 것보다 나중에 측정된 것이 오면 서비스에 알린다(인자: 서빙 셀이 바뀌었나).
    // 그래서 정기 1초 행 사이에 폰이 준 값도 버리지 않고 남는다. 같은 측정을 두 번 쓰지는 않는다.
    @Volatile var onNewCellInfo: ((handover: Boolean) -> Unit)? = null
    private var lastLoggedCellAtMs = Long.MIN_VALUE

    // 전체 Rx/Tx (Wi-Fi + 셀룰러)
    private var prevRxBytes       = TrafficStats.getTotalRxBytes()
    private var prevTxBytes       = TrafficStats.getTotalTxBytes()
    // 셀룰러 전용 Rx/Tx
    private var prevMobileRxBytes = TrafficStats.getMobileRxBytes()
    private var prevMobileTxBytes = TrafficStats.getMobileTxBytes()
    private var prevTimeMs        = System.currentTimeMillis()

    @Volatile private var lastLocation: Location? = null
    @Volatile private var locationProvider = "none"  // 마지막 위치를 준 provider 이름
    @Volatile private var locationRealtimeNs = 0L    // 마지막 위치 fix의 측정 시각 (elapsedRealtime 기준)

    private val fusedClient: FusedLocationProviderClient =
        LocationServices.getFusedLocationProviderClient(context)
    @Volatile private var usingFused = false

    // ── 가속도 센서 기반 속도 추정 ────────────────────────────────────────────
    private val linearAccelSensor = sensorMgr.getDefaultSensor(Sensor.TYPE_LINEAR_ACCELERATION)
    @Volatile private var imuVelocityMs = 0f
    @Volatile private var imuLastTimeNs = 0L

    private val imuListener = object : SensorEventListener {
        override fun onSensorChanged(event: SensorEvent) {
            val ax = event.values[0]; val ay = event.values[1]
            val aHoriz = sqrt((ax * ax + ay * ay).toDouble()).toFloat()
            val nowNs  = event.timestamp
            if (imuLastTimeNs > 0L) {
                val dtSec = (nowNs - imuLastTimeNs) * 1e-9f
                imuVelocityMs = if (aHoriz > 0.3f)
                    (imuVelocityMs + aHoriz * dtSec).coerceAtMost(80f)
                else
                    (imuVelocityMs * (1f - dtSec * 1.5f)).coerceAtLeast(0f)
            }
            imuLastTimeNs = nowNs
        }
        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
    }

    // ── 기압계 — 지하 진입/역간 이동 감지 (센서 없는 단말은 null 유지) ─────────
    private val pressureSensor = sensorMgr.getDefaultSensor(Sensor.TYPE_PRESSURE)
    @Volatile private var lastPressureHpa: Float? = null

    private val pressureListener = object : SensorEventListener {
        override fun onSensorChanged(event: SensorEvent) { lastPressureHpa = event.values[0] }
        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
    }

    fun startSensors() {
        linearAccelSensor?.let { sensorMgr.registerListener(imuListener, it, SensorManager.SENSOR_DELAY_GAME) }
        pressureSensor?.let { sensorMgr.registerListener(pressureListener, it, SensorManager.SENSOR_DELAY_NORMAL) }
        wifiScanner.start()
    }

    fun stopSensors() {
        sensorMgr.unregisterListener(imuListener)
        sensorMgr.unregisterListener(pressureListener)
        wifiScanner.stop()
        imuVelocityMs = 0f; imuLastTimeNs = 0L
        lastPressureHpa = null
    }

    // ── 핸드오버 / 핑퐁 감지 ─────────────────────────────────────────────────
    private data class HandoverResult(
        val handover: Boolean,
        val pingPong: Boolean,
        val prevCellId: String,
        val prevRsrp: Int?,
        val prevRsrq: Int?
    )

    private val cellHistory       = ArrayDeque<Pair<String, Long>>()
    private var lastCellId        = ""
    private var lastRsrp: Int?    = null
    private var lastRsrq: Int?    = null
    private var lastHandoverMs    = 0L           // cell_duration_s 계산용
    private var prevSampleRsrp: Int? = null      // rsrp_delta 계산용
    private var prevSampleSinr: Int? = null      // sinr_delta 계산용

    // 서빙셀 변경 시 서비스가 즉시 수집하도록 알리는 콜백 (API 31+)
    var onCellChangeDetected: (() -> Unit)? = null

    private fun checkHandover(newCellId: String, nowMs: Long, curRsrp: Int?, curRsrq: Int?): HandoverResult {
        if (newCellId.isEmpty() || newCellId == lastCellId) {
            lastRsrp = curRsrp; lastRsrq = curRsrq
            return HandoverResult(false, false, "", null, null)
        }
        if (lastCellId.isEmpty()) {
            lastCellId = newCellId; lastRsrp = curRsrp; lastRsrq = curRsrq
            return HandoverResult(false, false, "", null, null)
        }
        val pingPong = cellHistory.any { (id, ts) -> id == newCellId && (nowMs - ts) < 30_000L }
        cellHistory.addFirst(Pair(lastCellId, nowMs))
        // 개수 제한 대신 30초 이상 지난 항목 제거 — 지하철 고빈도 HO에서 핑퐁 누락 방지
        while (cellHistory.isNotEmpty() && (nowMs - cellHistory.last().second) > 30_000L)
            cellHistory.removeLast()
        lastHandoverMs = nowMs
        val result = HandoverResult(true, pingPong, lastCellId, lastRsrp, lastRsrq)
        lastCellId = newCellId; lastRsrp = curRsrp; lastRsrq = curRsrq
        return result
    }

    // 위치를 받은 시각이 아니라 fix가 실제로 측정된 시각을 기록한다.
    // getLastKnownLocation()은 몇 분~몇 시간 전 위치를 줄 수 있어서, 받은 시각으로 두면
    // 옛날 위치가 location_age_s=0 으로 찍힌다.
    private fun setLocation(loc: Location, provider: String) {
        lastLocation       = loc
        locationProvider   = provider
        locationRealtimeNs = loc.elapsedRealtimeNanos
    }

    private val gpsListener = LocationListener { loc -> setLocation(loc, "gps") }
    private val netListener = LocationListener { loc ->
        if (lastLocation == null || loc.accuracy < (lastLocation?.accuracy ?: Float.MAX_VALUE))
            setLocation(loc, "network")
    }
    private val locationCallback = object : LocationCallback() {
        override fun onLocationResult(result: LocationResult) {
            setLocation(result.lastLocation ?: return, "fused")
        }
    }

    @Volatile private var displayOverrideType = "NONE"
    @Volatile private var displayIs5G         = false

    @Suppress("DEPRECATION")
    private var phoneStateListener: PhoneStateListener? = null
    @Volatile private var telephonyCallbackRef: Any? = null

    // ── 위치 업데이트 ─────────────────────────────────────────────────────────

    @SuppressLint("MissingPermission")
    fun startLocationUpdates() {
        if (!hasLocation()) return

        // 시작 직후 쓸 마지막 알려진 위치를 미리 채워 둠
        runCatching {
            listOf(LocationManager.GPS_PROVIDER, LocationManager.NETWORK_PROVIDER).forEach { p ->
                if (lm.isProviderEnabled(p))
                    lm.getLastKnownLocation(p)?.let { loc ->
                        if (lastLocation == null || loc.accuracy < (lastLocation?.accuracy ?: Float.MAX_VALUE))
                            setLocation(loc, p)
                    }
            }
        }

        // FusedLocationProviderClient (GPS + Wi-Fi + 기지국 융합, OS가 자동 선택)
        runCatching {
            val req = LocationRequest.Builder(Priority.PRIORITY_HIGH_ACCURACY, 2000L)
                .setMinUpdateIntervalMillis(1000L)
                .build()
            fusedClient.requestLocationUpdates(req, locationCallback, Looper.getMainLooper())
            fusedClient.lastLocation.addOnSuccessListener { loc ->
                if (loc != null && (lastLocation == null || loc.accuracy < (lastLocation?.accuracy ?: Float.MAX_VALUE)))
                    setLocation(loc, "fused")
            }
            usingFused = true
        }.onFailure {
            // Google Play Services 없는 기기 — 구형 LocationManager로 폴백
            usingFused = false
            runCatching {
                lm.requestLocationUpdates(LocationManager.GPS_PROVIDER, 2000L, 1f, gpsListener)
                if (lm.isProviderEnabled(LocationManager.NETWORK_PROVIDER))
                    lm.requestLocationUpdates(LocationManager.NETWORK_PROVIDER, 2000L, 1f, netListener)
            }
        }
    }

    fun stopLocationUpdates() {
        if (usingFused) runCatching { fusedClient.removeLocationUpdates(locationCallback) }
        runCatching { lm.removeUpdates(gpsListener) }
        runCatching { lm.removeUpdates(netListener) }
        usingFused = false
    }

    // ── 5G NSA 감지 리스너 ────────────────────────────────────────────────────

    fun startTelephonyListener() {
        when {
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.S -> registerTelephonyCallback()
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.R -> registerDisplayInfoListener()
        }
    }

    fun stopTelephonyListener() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) unregisterTelephonyCallback()
        else {
            @Suppress("DEPRECATION")
            phoneStateListener?.let { tel.listen(it, PhoneStateListener.LISTEN_NONE) }
            phoneStateListener = null
        }
        displayOverrideType = "NONE"; displayIs5G = false
    }

    @RequiresApi(Build.VERSION_CODES.S)
    private fun unregisterTelephonyCallback() {
        telephonyCallbackRef?.let {
            @Suppress("UNCHECKED_CAST")
            tel.unregisterTelephonyCallback(it as TelephonyCallback)
        }
        telephonyCallbackRef = null
    }

    @RequiresApi(Build.VERSION_CODES.S)
    private fun registerTelephonyCallback() {
        val cb = object : TelephonyCallback(),
            TelephonyCallback.DisplayInfoListener,
            TelephonyCallback.CellInfoListener {

            override fun onDisplayInfoChanged(info: TelephonyDisplayInfo) {
                displayOverrideType = when (info.overrideNetworkType) {
                    TelephonyDisplayInfo.OVERRIDE_NETWORK_TYPE_NR_NSA      -> "NR_NSA"
                    TelephonyDisplayInfo.OVERRIDE_NETWORK_TYPE_NR_ADVANCED -> "NR_ADVANCED"
                    TelephonyDisplayInfo.OVERRIDE_NETWORK_TYPE_LTE_CA      -> "LTE_CA"
                    else                                                    -> "NONE"
                }
                displayIs5G =
                    info.overrideNetworkType == TelephonyDisplayInfo.OVERRIDE_NETWORK_TYPE_NR_NSA ||
                    info.overrideNetworkType == TelephonyDisplayInfo.OVERRIDE_NETWORK_TYPE_NR_ADVANCED
            }

            override fun onCellInfoChanged(cellInfos: List<CellInfo>) {
                onFreshCells(cellInfos)
                val newId = extractServingId(cellInfos)
                if (newId.isNotEmpty() && newId != lastCellId) onCellChangeDetected?.invoke()
            }
        }
        telephonyCallbackRef = cb
        tel.registerTelephonyCallback(context.mainExecutor, cb)
    }

    private fun extractServingId(cells: List<CellInfo>): String {
        for (cell in cells) {
            if (!cell.isRegistered) continue
            return when (cell) {
                is CellInfoLte -> cell.cellIdentity.ci.validToString()
                is CellInfoNr  -> (cell.cellIdentity as CellIdentityNr).nci.validToString()
                else           -> ""
            }
        }
        return ""
    }

    /** 셀 목록이 측정된 시각 (elapsedRealtime 기준 ms). API 30+: timestampMillis, API 29: getTimeStamp()(ns) */
    private fun measuredAtMs(cells: List<CellInfo>?): Long? = cells?.firstOrNull()?.let { c ->
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) c.timestampMillis
        else @Suppress("DEPRECATION") (c.timeStamp / 1_000_000L)
    }

    /** 새로 받은 셀 목록을 버퍼에 담는다 — 메인 스레드(mainExecutor)에서만 불린다. */
    private fun onFreshCells(cells: List<CellInfo>) {
        val at = measuredAtMs(cells) ?: return
        if (at < (measuredAtMs(freshCells) ?: Long.MIN_VALUE)) return   // 늦게 도착한 옛 응답
        freshCells = cells
        val sid = extractServingId(cells)
        if (lastCellId.isNotEmpty() && sid == lastCellId) preHoCells = cells
        if (at > lastLoggedCellAtMs) onNewCellInfo?.invoke(sid.isNotEmpty() && lastCellId.isNotEmpty() && sid != lastCellId)
    }

    @RequiresApi(Build.VERSION_CODES.R)
    @Suppress("DEPRECATION")
    private fun registerDisplayInfoListener() {
        val listener = object : PhoneStateListener() {
            override fun onDisplayInfoChanged(info: TelephonyDisplayInfo) {
                displayOverrideType = when (info.overrideNetworkType) {
                    TelephonyDisplayInfo.OVERRIDE_NETWORK_TYPE_NR_NSA      -> "NR_NSA"
                    TelephonyDisplayInfo.OVERRIDE_NETWORK_TYPE_NR_ADVANCED -> "NR_ADVANCED"
                    TelephonyDisplayInfo.OVERRIDE_NETWORK_TYPE_LTE_CA      -> "LTE_CA"
                    else                                                    -> "NONE"
                }
                displayIs5G =
                    info.overrideNetworkType == TelephonyDisplayInfo.OVERRIDE_NETWORK_TYPE_NR_NSA ||
                    info.overrideNetworkType == TelephonyDisplayInfo.OVERRIDE_NETWORK_TYPE_NR_ADVANCED
            }
        }
        phoneStateListener = listener
        tel.listen(listener, PhoneStateListener.LISTEN_DISPLAY_INFO_CHANGED)
    }

    // ── 데이터 수집 ───────────────────────────────────────────────────────────

    @SuppressLint("MissingPermission")
    fun collect(): NetworkRecord {
        val now       = System.currentTimeMillis()
        val elapsedMs = (now - prevTimeMs).coerceAtLeast(1L)

        // 전체 Rx/Tx
        val curRx    = TrafficStats.getTotalRxBytes()
        val curTx    = TrafficStats.getTotalTxBytes()
        val rxSpeed  = speedBps(prevRxBytes, curRx, elapsedMs)
        val txSpeed  = speedBps(prevTxBytes, curTx, elapsedMs)
        prevRxBytes  = curRx; prevTxBytes = curTx

        // 셀룰러 전용 Rx/Tx — getMobileRxBytes() 미지원 단말은 -1 반환
        val curMobileRx      = TrafficStats.getMobileRxBytes()
        val curMobileTx      = TrafficStats.getMobileTxBytes()
        val mobileRxSpeed    = if (curMobileRx >= 0 && prevMobileRxBytes >= 0)
            speedBps(prevMobileRxBytes, curMobileRx, elapsedMs) else 0L
        val mobileTxSpeed    = if (curMobileTx >= 0 && prevMobileTxBytes >= 0)
            speedBps(prevMobileTxBytes, curMobileTx, elapsedMs) else 0L
        if (curMobileRx >= 0) prevMobileRxBytes = curMobileRx
        if (curMobileTx >= 0) prevMobileTxBytes = curMobileTx

        prevTimeMs = now

        val wifiActive = isWifiActive()

        // location_source / location_age_s 계산
        val locationAgeMs   = if (locationRealtimeNs > 0L)
            (SystemClock.elapsedRealtimeNanos() - locationRealtimeNs) / 1_000_000L else null
        val effectiveSource = when {
            lastLocation == null                               -> "none"
            locationAgeMs != null && locationAgeMs > 60_000L  -> "stale_$locationProvider"
            else                                               -> locationProvider
        }
        val locationAgeSec  = locationAgeMs?.let { (it / 1000L).toInt() }

        val location: Location? = lastLocation

        location?.takeIf { it.hasSpeed() && it.speed > 0.1f }?.let { loc ->
            imuVelocityMs = loc.speed
            imuLastTimeNs = 0L
        }
        val imuSpeed = imuVelocityMs.takeIf { it > 0f || linearAccelSensor != null }

        var networkType         = "UNKNOWN"
        var overrideNetworkType = "NONE"
        var generation          = "UNKNOWN"
        var is5G                = false
        var is5GActual          = false
        var is5GDisplay         = false
        var nrCellSeen          = false
        var nrServingCellSeen   = false
        var servingCellId       = ""
        var rsrp: Int?          = null; var rsrq: Int?    = null
        var rssi: Int?          = null; var sinrSnr: Int? = null
        var signalLevel: Int?   = null
        var csiRsrp: Int?       = null; var csiRsrq: Int? = null; var csiSinr: Int? = null
        var servingPci: Int?    = null; var servingFreqArfcn: Int? = null
        var servingBandStr      = ""
        var servingTac: Int?    = null
        var mcc                 = ""; var mnc = ""
        var timingAdvanceLte: Int? = null
        var nrNeighborCount     = 0; var lteNeighborCount = 0; var neighborCount = 0

        // 이웃셀을 (rsrp, JSONObject) 쌍으로 수집한 뒤 RSRP 내림차순 정렬
        val nbrList = mutableListOf<NbrEntry>()

        // 이웃셀 최강 RSRP 추적 (LTE·NR만 — WCDMA/GSM은 목록에만 넣는다)
        var bestNbrRsrp: Int? = null; var bestNbrPci: Int? = null; var bestNbrArfcn: Int? = null
        fun addNeighbor(e: NbrEntry) {
            nbrList.add(e)
            if (e.forBest && e.rsrp != Int.MIN_VALUE && (bestNbrRsrp == null || e.rsrp > bestNbrRsrp!!)) {
                bestNbrRsrp = e.rsrp; bestNbrPci = e.pci; bestNbrArfcn = e.arfcn
            }
        }

        // allCellInfo는 비용 있는 binder 호출이라 한 행에서 한 번만 읽고 재사용한다.
        // (두 번 읽으면 신선도 계산과 셀 파싱이 서로 다른 시점의 스냅샷을 볼 수 있다)
        // 1초 버퍼(freshCells)가 OS 캐시보다 새로 측정된 것이면 그쪽을 쓴다.
        val cachedCells: List<CellInfo>? =
            if (hasLocation()) runCatching { tel.allCellInfo }.getOrNull() else null
        val bufferedCells = freshCells
        val cellInfoList: List<CellInfo>? =
            if ((measuredAtMs(bufferedCells) ?: Long.MIN_VALUE) > (measuredAtMs(cachedCells) ?: Long.MIN_VALUE))
                bufferedCells else cachedCells
        measuredAtMs(cellInfoList)?.let { if (it > lastLoggedCellAtMs) lastLoggedCellAtMs = it }

        // allCellInfo 데이터 신선도 — 클수록 stale (정상: <5000ms)
        // API 30+: timestampMillis(ms), API 29: getTimeStamp()(ns, deprecated)
        val cellInfoAgeMs: Long? = cellInfoList?.firstOrNull()?.let { firstCell ->
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                SystemClock.elapsedRealtime() - firstCell.timestampMillis
            } else {
                @Suppress("DEPRECATION")
                (SystemClock.elapsedRealtimeNanos() - firstCell.timeStamp) / 1_000_000L
            }
        }

        runCatching {
            networkType = resolveNetworkType()
            is5GActual  = networkType == "NR(5G)"
            overrideNetworkType = displayOverrideType
            is5GDisplay         = displayIs5G

            cellInfoList?.forEach { cell ->
                val serving = cell.isRegistered
                when (cell) {
                    is CellInfoLte -> {
                        val sig = cell.cellSignalStrength
                        val id  = cell.cellIdentity.ci.validToString()
                        if (serving) {
                            servingCellId    = id
                            rsrp             = sig.rsrp.valid()
                            rsrq             = sig.rsrq.valid()
                            rssi             = sig.rssi.valid()
                            sinrSnr          = sig.rssnr.valid()
                            signalLevel      = sig.level
                            timingAdvanceLte = sig.timingAdvance.valid()
                            servingPci       = cell.cellIdentity.pci.valid()
                            servingFreqArfcn = cell.cellIdentity.earfcn.valid()
                            servingTac       = cell.cellIdentity.tac.valid()
                            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S)
                                servingBandStr = cell.cellIdentity.bands.joinToString(",")
                            cell.cellIdentity.mccString?.let { mcc = it }
                            cell.cellIdentity.mncString?.let { mnc = it }
                        } else {
                            neighborEntry(cell)?.let { addNeighbor(it) }
                            lteNeighborCount++; neighborCount++
                        }
                    }
                    is CellInfoNr -> {
                        nrCellSeen = true
                        val sig      = cell.cellSignalStrength as CellSignalStrengthNr
                        val identity = cell.cellIdentity      as CellIdentityNr
                        val nci = identity.nci.validToString()
                        if (serving) {
                            nrServingCellSeen = true
                            servingCellId    = nci
                            rsrp             = sig.ssRsrp.valid()
                            rsrq             = sig.ssRsrq.valid()
                            sinrSnr          = sig.ssSinr.valid()
                            signalLevel      = sig.level
                            csiRsrp          = sig.csiRsrp.valid()
                            csiRsrq          = sig.csiRsrq.valid()
                            csiSinr          = sig.csiSinr.valid()
                            servingPci       = identity.pci.valid()
                            servingFreqArfcn = identity.nrarfcn.valid()
                            servingTac       = identity.tac.valid()
                            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S)
                                servingBandStr = identity.bands.joinToString(",")
                            identity.mccString?.let { mcc = it }
                            identity.mncString?.let { mnc = it }
                        } else {
                            neighborEntry(cell)?.let { addNeighbor(it) }
                            nrNeighborCount++; neighborCount++
                        }
                    }
                    is CellInfoWcdma -> if (!serving) {
                        neighborEntry(cell)?.let { addNeighbor(it) }; neighborCount++
                    }
                    is CellInfoGsm -> if (!serving) {
                        neighborEntry(cell)?.let { addNeighbor(it) }; neighborCount++
                    }
                }
            }
            is5G       = is5GActual || is5GDisplay || nrServingCellSeen
            generation = toGeneration(networkType, is5G)
        }

        // 이웃셀 RSRP 내림차순 정렬 후 JSONArray 구성
        nbrList.sortByDescending { it.rsrp }
        val neighbors = JSONArray().also { arr -> nbrList.forEach { arr.put(it.json) } }

        // 핸드오버 직전 목록 후보: 1초 버퍼 중 서빙셀이 아직 이전 셀(lastCellId)인 가장 최근 것.
        // checkHandover()가 lastCellId를 바꾸기 전에 골라 둔다.
        val preHo = preHoCells?.takeIf { lastCellId.isNotEmpty() && extractServingId(it) == lastCellId }

        val ho = checkHandover(servingCellId, now, rsrp, rsrq)

        // 이전 샘플 대비 변화량 (핸드오버 직후는 셀이 바뀌므로 null)
        val rsrpDelta  = if (!ho.handover) rsrp?.let { r -> prevSampleRsrp?.let { p -> r - p } } else null
        val sinrDelta  = if (!ho.handover) sinrSnr?.let { s -> prevSampleSinr?.let { p -> s - p } } else null
        prevSampleRsrp = rsrp
        prevSampleSinr = sinrSnr

        val cellDurationS = if (lastHandoverMs > 0L) (now - lastHandoverMs) / 1000L else 0L
        val hoCount30s    = cellHistory.count { (_, ts) -> (now - ts) < 30_000L }

        // 핸드오버 행에는 직전 이웃 리스트(pre-HO 스냅샷)와 그 나이를 함께 기록한다.
        // 1초 버퍼의 것이 직전 tick 목록보다 새로우면 그것을, 아니면 직전 tick 목록을 쓴다.
        val neighborsStr = neighbors.toString()
        val nowRt        = SystemClock.elapsedRealtime()
        var prevNbrJson  = ""
        var prevNbrAgeMs: Long? = null
        if (ho.handover) {
            val preHoAt = measuredAtMs(preHo)
            if (preHo != null && preHoAt != null && preHoAt > lastNeighborsAtMs) {
                prevNbrJson  = neighborsJsonOf(preHo)
                prevNbrAgeMs = nowRt - preHoAt
            } else {
                prevNbrJson  = lastNeighborsJson
                prevNbrAgeMs = if (lastNeighborsAtMs > 0L) nowRt - lastNeighborsAtMs else null
            }
        }
        lastNeighborsJson = neighborsStr
        lastNeighborsAtMs = measuredAtMs(cellInfoList) ?: 0L
        // 이번 목록은 지금 서빙셀(= 갱신된 lastCellId) 기준 — 다음 핸드오버의 직전 목록 후보
        if (cellInfoList != null && servingCellId.isNotEmpty() && servingCellId == lastCellId) preHoCells = cellInfoList

        // Wi-Fi 핑거프린트 스냅샷
        val wifiSnap = wifiScanner.snapshot()

        // 앵커 소비 (역 태그 시 1회)
        val anchor = pendingAnchor
        pendingAnchor = null

        // 속도 측정 결과 소비 (speedtest 행에만 1회)
        val st = pendingSpeedTest
        pendingSpeedTest = null

        // 지속 부하 실측 속도 — 버스트가 아니라 계속 흐르므로 매 행 그대로 기록한다
        val dlMbps = externalDlMbps
        val ulMbps = externalUlMbps

        return NetworkRecord(
            timestamp           = now,
            activity            = activityTag,
            latitude            = location?.latitude,
            longitude           = location?.longitude,
            gpsAccuracyM        = location?.accuracy,
            gpsSpeedMs          = location?.takeIf { it.hasSpeed() }?.speed,
            gpsBearing          = location?.takeIf { it.hasBearing() }?.bearing,
            gpsAltitude         = location?.takeIf { it.hasAltitude() }?.altitude,
            locationSource      = effectiveSource,
            locationAgeS        = locationAgeSec,
            networkType         = networkType,
            overrideNetworkType = overrideNetworkType,
            generation          = generation,
            is5G                = is5G,
            is5GActual          = is5GActual,
            is5GDisplay         = is5GDisplay,
            nrCellSeen          = nrCellSeen,
            nrServingCellSeen   = nrServingCellSeen,
            servingCellId       = servingCellId,
            servingPci          = servingPci,
            servingFreqArfcn    = servingFreqArfcn,
            servingBandStr      = servingBandStr,
            servingTac          = servingTac,
            mcc                 = mcc,
            mnc                 = mnc,
            rsrp                = rsrp,
            rsrq                = rsrq,
            rssi                = rssi,
            sinrSnr             = sinrSnr,
            signalLevel         = signalLevel,
            timingAdvanceLte    = timingAdvanceLte,
            csiRsrp             = csiRsrp,
            csiRsrq             = csiRsrq,
            csiSinr             = csiSinr,
            rxSpeedBps          = rxSpeed,
            txSpeedBps          = txSpeed,
            mobileRxSpeedBps    = mobileRxSpeed,
            mobileTxSpeedBps    = mobileTxSpeed,
            wifiActive          = wifiActive,
            neighborCount       = neighborCount,
            nrNeighborCount     = nrNeighborCount,
            lteNeighborCount    = lteNeighborCount,
            bestNbrRsrp         = bestNbrRsrp,
            bestNbrPci          = bestNbrPci,
            bestNbrArfcn        = bestNbrArfcn,
            imuSpeedMs          = imuSpeed,
            handoverDetected    = ho.handover,
            pingPongDetected    = ho.pingPong,
            collectTrigger      = collectTrigger,
            cellDurationS       = cellDurationS,
            hoCount30s          = hoCount30s,
            rsrpDelta           = rsrpDelta,
            sinrDelta           = sinrDelta,
            cellInfoAgeMs       = cellInfoAgeMs,
            prevServingCellId   = ho.prevCellId,
            prevRsrp            = ho.prevRsrp,
            prevRsrq            = ho.prevRsrq,
            neighborsJson       = neighborsStr,
            pressureHpa         = lastPressureHpa,
            rttMs               = externalRttMs,
            probeDlMbps         = dlMbps,
            probeUlMbps         = ulMbps,
            wifiApCount         = wifiSnap?.apCount,
            wifiScanAgeS        = wifiSnap?.ageS,
            anchorStation       = anchor?.name ?: "",
            anchorLat           = anchor?.lat,
            anchorLon           = anchor?.lon,
            wifiScanJson        = wifiSnap?.json ?: "",
            prevNeighborsJson   = prevNbrJson,
            prevNeighborsAgeMs  = prevNbrAgeMs,
            speedtestDlMbps     = st?.mbps,
            speedtestBytes      = st?.bytes,
            speedtestMs         = st?.durationMs,
            speedtestTtfbMs     = st?.ttfbMs,
            speedtestReason     = st?.reason ?: "",
            speed1sMbps         = externalSpeed1sMbps,
            screenOn            = externalScreenOn
        )
    }

    // ── 이웃셀 JSON ───────────────────────────────────────────────────────────

    /** 이웃셀 한 개 — rsrp는 정렬용(없으면 Int.MIN_VALUE), forBest는 best_nbr_* 후보 여부(LTE·NR) */
    private data class NbrEntry(val rsrp: Int, val pci: Int?, val arfcn: Int?, val forBest: Boolean, val json: JSONObject)

    /** 서빙이 아닌 셀 하나를 neighbors_json 항목으로 — 정기 행과 1초 버퍼의 pre-HO 목록이 같은 형식을 쓴다. */
    private fun neighborEntry(cell: CellInfo): NbrEntry? = when (cell) {
        is CellInfoLte -> {
            val sig     = cell.cellSignalStrength
            val id      = cell.cellIdentity.ci.validToString()
            val nPci    = cell.cellIdentity.pci.valid()
            val nEarfcn = cell.cellIdentity.earfcn.valid()
            NbrEntry(sig.rsrp.valid() ?: Int.MIN_VALUE, nPci, nEarfcn, true, JSONObject().apply {
                put("type",   "LTE")
                putOpt("cell_id", id.ifEmpty { null })
                put("pci",    nPci.toJsonOrNull())
                put("earfcn", nEarfcn.toJsonOrNull())
                put("tac",    cell.cellIdentity.tac.toJsonOrNull())
                put("rsrp",   sig.rsrp.toJsonOrNull())
                put("rsrq",   sig.rsrq.toJsonOrNull())
                put("rssi",   sig.rssi.toJsonOrNull())
                put("snr",    sig.rssnr.toJsonOrNull())
                put("ta",     sig.timingAdvance.toJsonOrNull())
                put("level",  sig.level)
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S)
                    put("bands", cell.cellIdentity.bands.joinToString(","))
            })
        }
        is CellInfoNr -> {
            val sig      = cell.cellSignalStrength as CellSignalStrengthNr
            val identity = cell.cellIdentity      as CellIdentityNr
            val nci    = identity.nci.validToString()
            val nPci   = identity.pci.valid()
            val nArfcn = identity.nrarfcn.valid()
            NbrEntry(sig.ssRsrp.valid() ?: Int.MIN_VALUE, nPci, nArfcn, true, JSONObject().apply {
                put("type",     "NR(5G)")
                putOpt("nci",      nci.ifEmpty { null })
                put("pci",      nPci.toJsonOrNull())
                put("arfcn",    nArfcn.toJsonOrNull())
                put("tac",      identity.tac.toJsonOrNull())
                put("ss_rsrp",  sig.ssRsrp.toJsonOrNull())
                put("ss_rsrq",  sig.ssRsrq.toJsonOrNull())
                put("ss_sinr",  sig.ssSinr.toJsonOrNull())
                put("csi_rsrp", sig.csiRsrp.toJsonOrNull())
                put("csi_rsrq", sig.csiRsrq.toJsonOrNull())
                put("csi_sinr", sig.csiSinr.toJsonOrNull())
                put("level",    sig.level)
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S)
                    put("bands", identity.bands.joinToString(","))
            })
        }
        is CellInfoWcdma -> NbrEntry(cell.cellSignalStrength.dbm, null, null, false, JSONObject().apply {
            put("type",   "WCDMA")
            put("cid",    cell.cellIdentity.cid)
            put("psc",    cell.cellIdentity.psc)
            put("uarfcn", cell.cellIdentity.uarfcn)
            put("dbm",    cell.cellSignalStrength.dbm)
            put("level",  cell.cellSignalStrength.level)
        })
        is CellInfoGsm -> NbrEntry(cell.cellSignalStrength.dbm, null, null, false, JSONObject().apply {
            put("type",  "GSM")
            put("cid",   cell.cellIdentity.cid)
            put("arfcn", cell.cellIdentity.arfcn)
            put("bsic",  cell.cellIdentity.bsic)
            put("dbm",   cell.cellSignalStrength.dbm)
            put("level", cell.cellSignalStrength.level)
        })
        else -> null
    }

    /** 셀 목록 → neighbors_json 문자열 (서빙 제외, RSRP 내림차순) */
    private fun neighborsJsonOf(cells: List<CellInfo>): String {
        val arr = JSONArray()
        cells.filter { !it.isRegistered }.mapNotNull { neighborEntry(it) }
            .sortedByDescending { it.rsrp }.forEach { arr.put(it.json) }
        return arr.toString()
    }

    // ── 헬퍼 ─────────────────────────────────────────────────────────────────

    /**
     * 모뎀에 셀 정보 갱신 요청 (API 29+, 비동기). 서비스가 1초마다 부른다.
     * 응답은 1초 버퍼(freshCells / preHoCells)에 담겨 collect()와 핸드오버 행의 직전 이웃 목록에 쓰인다.
     */
    @SuppressLint("MissingPermission")
    fun refreshCellInfo() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q && hasLocation()) {
            runCatching {
                tel.requestCellInfoUpdate(context.mainExecutor,
                    object : TelephonyManager.CellInfoCallback() {
                        override fun onCellInfo(cellInfos: MutableList<CellInfo>) { onFreshCells(cellInfos) }
                        override fun onError(errorCode: Int, detail: Throwable?) {}
                    })
            }
        }
    }

    private fun isWifiActive(): Boolean {
        val caps = cm.getNetworkCapabilities(cm.activeNetwork ?: return false) ?: return false
        return caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI)
    }

    @SuppressLint("MissingPermission")
    private fun resolveNetworkType(): String = runCatching {
        when (tel.dataNetworkType) {
            TelephonyManager.NETWORK_TYPE_NR       -> "NR(5G)"
            TelephonyManager.NETWORK_TYPE_LTE      -> "LTE"
            TelephonyManager.NETWORK_TYPE_HSPAP    -> "HSPA+"
            TelephonyManager.NETWORK_TYPE_HSPA     -> "HSPA"
            TelephonyManager.NETWORK_TYPE_HSUPA    -> "HSUPA"
            TelephonyManager.NETWORK_TYPE_HSDPA    -> "HSDPA"
            TelephonyManager.NETWORK_TYPE_UMTS     -> "UMTS"
            TelephonyManager.NETWORK_TYPE_EDGE     -> "EDGE"
            TelephonyManager.NETWORK_TYPE_GPRS     -> "GPRS"
            TelephonyManager.NETWORK_TYPE_GSM      -> "GSM"
            TelephonyManager.NETWORK_TYPE_TD_SCDMA -> "TD-SCDMA"
            TelephonyManager.NETWORK_TYPE_IWLAN    -> "IWLAN"
            else -> "UNKNOWN"
        }
    }.getOrDefault("UNKNOWN")

    private fun toGeneration(type: String, is5G: Boolean) = when {
        is5G                                                                    -> "5G"
        type == "LTE"                                                           -> "4G"
        type in setOf("HSPA+", "HSPA", "HSUPA", "HSDPA", "UMTS", "TD-SCDMA") -> "3G"
        type in setOf("EDGE", "GPRS", "GSM")                                   -> "2G"
        else                                                                    -> "UNKNOWN"
    }

    private fun speedBps(prev: Long, cur: Long, elapsedMs: Long): Long {
        if (prev < 0 || cur < 0 || cur < prev) return 0L
        return (cur - prev) * 1000L / elapsedMs
    }

    private fun Int.valid(): Int? =
        takeUnless { it == Int.MAX_VALUE || it == Int.MIN_VALUE || it == CellInfo.UNAVAILABLE }

    // nullable/non-nullable 모두 처리하는 단일 버전
    private fun Int?.toJsonOrNull(): Any =
        if (this == null || this == Int.MAX_VALUE || this == Int.MIN_VALUE || this == CellInfo.UNAVAILABLE)
            JSONObject.NULL else this

    private fun Int.validToString(): String =
        if (this == Int.MAX_VALUE || this == Int.MIN_VALUE || this == CellInfo.UNAVAILABLE)
            "" else this.toString()

    private fun Long.validToString(): String =
        if (this == Long.MAX_VALUE || this == Long.MIN_VALUE) "" else this.toString()

    private fun hasLocation() =
        ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_FINE_LOCATION) ==
                PackageManager.PERMISSION_GRANTED
}
