package com.networktracker.service

import android.app.*
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.PowerManager
import androidx.core.content.ContextCompat
import com.networktracker.ui.PocketActivity
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import androidx.core.app.NotificationCompat
import com.networktracker.collector.ActiveProbe
import com.networktracker.collector.KakaoStationResolver
import android.widget.Toast
import com.networktracker.collector.NetworkDataCollector
import com.networktracker.data.NetworkRecord
import com.networktracker.logger.CsvLogger
import com.networktracker.ui.MainActivity
import java.io.File

class NetworkLoggingService : Service() {

    companion object {
        const val ACTION_STOP        = "com.networktracker.STOP"
        const val ACTION_TAG_STATION = "com.networktracker.TAG_STATION"
        const val EXTRA_INTERVAL     = "interval_ms"
        const val EXTRA_ACTIVITY_TAG = "activity_tag"
        const val EXTRA_PROBE_DL     = "probe_dl_enabled"
        const val EXTRA_PROBE_UL     = "probe_ul_enabled"
        /** 속도 측정 간격(ms). 0이면 끔. */
        const val EXTRA_SPEEDTEST_MS = "speedtest_interval_ms"
        /** v1.5: true면 페이싱 없는 다운로드를 계속 흘리고 매 행에 직전 1초 속도를 기록한다. */
        const val EXTRA_SPEED_1S     = "speed_1s_enabled"
        const val EXTRA_STATION_NAME = "station_name"
        /** v1.6: true면 측정 중 화면이 꺼질 때 주머니 모드(검은 화면)로 다시 켠다 */
        const val EXTRA_KEEP_SCREEN  = "keep_screen_on"
        private const val REWAKE_DELAY_MS = 1_000L   // 화면 꺼짐 감지 후 다시 켜기까지
        private const val REWAKE_RETRY_MS = 3_000L
        private const val REWAKE_MAX_TRY  = 3
        const val DEFAULT_INTERVAL   = 1_000L   // v1.5: 1초마다 서빙·이웃 행 기록 (v1.4까지 5초)
        private const val CELL_REFRESH_MS = 300L     // 셀 정보 갱신 요청 간격 (v1.7 0.3초 시험, v1.4~1.6 1초)
        private const val CELLINFO_MIN_GAP_MS = 200L // v1.5 새 셀 정보 행 사이 최소 간격
        private const val CHANNEL_ID = "nt_channel"
        private const val NOTIF_ID   = 1001

        @Volatile var isRunning   = false
        @Volatile var recordCount = 0
        @Volatile var activeFile: File? = null
        /** 마지막으로 수집한 레코드 — UI가 자체 수집 없이 읽어 쓰는 미리보기 소스. */
        @Volatile var lastRecord: NetworkRecord? = null
        /** 능동 프로브 상태(RTT/DL 두 줄) — 화면에 그대로 표시해 프로브가 도는지 바로 확인한다. */
        @Volatile var probeStatus: String = ""
        /** v1.6 이번 세션에서 꺼진 화면을 다시 켠 횟수 (화면 표시용) */
        @Volatile var screenRewakes = 0
    }

    private val handler = Handler(Looper.getMainLooper())
    private lateinit var collector: NetworkDataCollector
    private lateinit var csvLogger: CsvLogger
    private lateinit var probe: ActiveProbe
    private var intervalMs = DEFAULT_INTERVAL

    // 중복 수집 방지: 마지막 collect() 시각 추적 (timer tick과 핸드오버 콜백 동시 발화 대응)
    private var lastCollectMs = 0L
    // 익명 앵커 순번 — 세션 내 "stop_1", "stop_2", ... 로 기록
    private var anchorSeq = 0

    // ── v1.6 화면 꺼짐 대응 ──
    // 안드로이드는 화면이 꺼지면 셀 정보를 10초에 한 번만 새로 준다(켜짐 2초). 측정 중 화면이 꺼지면
    // (화면 자동 꺼짐이든 전원 버튼이든) 1초 뒤 주머니 모드 화면을 띄워 다시 켠다.
    private var keepScreen = false
    private var rewakeTry = 0
    private lateinit var power: PowerManager
    private var receiverOn = false

    private val screenReceiver = object : BroadcastReceiver() {
        override fun onReceive(c: Context, i: Intent) {
            when (i.action) {
                Intent.ACTION_SCREEN_OFF -> if (isRunning && keepScreen) {
                    rewakeTry = 0
                    handler.removeCallbacks(rewake)
                    handler.postDelayed(rewake, REWAKE_DELAY_MS)
                }
                Intent.ACTION_SCREEN_ON -> handler.removeCallbacks(rewake)
            }
        }
    }

    private val rewake: Runnable = object : Runnable {
        override fun run() {
            if (!isRunning || !keepScreen || power.isInteractive) return
            rewakeTry++
            // 1) 화면 켜기 — 잠깐만 잡는다. 켜진 뒤에는 주머니 모드 화면이 FLAG_KEEP_SCREEN_ON으로 유지한다.
            runCatching {
                @Suppress("DEPRECATION")
                power.newWakeLock(
                    PowerManager.SCREEN_DIM_WAKE_LOCK or PowerManager.ACQUIRE_CAUSES_WAKEUP or PowerManager.ON_AFTER_RELEASE,
                    "NetworkTracker:rewake"
                ).acquire(3_000L)
            }
            // 2) 잠금 화면 위에 검은 화면 — 백그라운드에서 화면을 띄우려면 '다른 앱 위에 표시' 허용이 필요하다
            runCatching {
                startActivity(Intent(this@NetworkLoggingService, PocketActivity::class.java)
                    .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_NO_ANIMATION))
            }
            screenRewakes++
            if (rewakeTry < REWAKE_MAX_TRY) handler.postDelayed(this, REWAKE_RETRY_MS)
        }
    }

    /** 프로브 결과를 collector에 주입하고 수집·기록한다. 모든 수집 경로가 이 함수를 거친다. */
    private fun doCollect(trigger: String) {
        collector.collectTrigger = trigger
        collector.externalRttMs  = probe.lastRttMs
        collector.externalDlMbps = probe.lastDlMbps
        collector.externalUlMbps = probe.lastUlMbps
        collector.externalSpeed1sMbps = probe.lastSpeed1sMbps
        collector.externalScreenOn = power.isInteractive
        val record = collector.collect()
        csvLogger.log(record)
        // 셀이 바뀐 행이면 새 셀에서 바로 속도를 잰다 — 즉시 수집(API 31+)이든 정기 수집이든 같은 경로.
        // 속도 측정이 꺼져 있거나, 직전 측정 직후(10초 안)면 프로브가 알아서 건너뛴다.
        if (record.handoverDetected) probe.requestSpeedTest("handover")
        recordCount = csvLogger.recordCount()
        lastRecord  = record
        probeStatus = probe.statusText()
        updateNotification()
    }

    private val tick = object : Runnable {
        override fun run() {
            lastCollectMs = System.currentTimeMillis()
            doCollect("periodic")
            handler.postDelayed(this, intervalMs)
        }
    }

    // v1.4: 셀 정보만 1초마다 새로 받아 둔다 — CSV 행은 위 tick 간격대로 쓰고, 응답은 collector의 1초 버퍼에 담긴다.
    // 정기 행은 1초 안쪽의 셀 정보를, 핸드오버 행은 1초 안쪽의 직전 이웃 목록을 쓰게 된다.
    private val cellRefresh = object : Runnable {
        override fun run() {
            collector.refreshCellInfo()
            handler.postDelayed(this, CELL_REFRESH_MS)
        }
    }

    override fun onCreate() {
        super.onCreate()
        collector = NetworkDataCollector(this)
        csvLogger = CsvLogger(this)
        probe     = ActiveProbe(this)
        power     = getSystemService(Context.POWER_SERVICE) as PowerManager
        createNotificationChannel()
    }

    /**
     * 모든 경로가 START_NOT_STICKY를 반환한다. 프로세스가 죽으면 세션 상태(수집기·CSV 파일)가
     * 함께 사라져 이어받을 수 없으므로, 시스템이 기본값으로 엉뚱한 새 세션을 시작하는 것보다
     * 조용히 멈추는 편이 데이터 무결성에 안전하다.
     */
    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        // 시스템 재시작 등으로 intent가 없으면 세션 설정도 없다 — 임의 세션을 만들지 않는다.
        if (intent == null) {
            if (!isRunning) stopSelf()
            return START_NOT_STICKY
        }

        when (intent.action) {
            ACTION_STOP -> { stopSelf(); return START_NOT_STICKY }
            ACTION_TAG_STATION -> {
                // 지하 구간 수동 역 태그.
                // 이름 있음 → 카카오 Local API로 좌표 조회 후 anchor 행 기록.
                // 이름 없음 → 즉시 타임스탬프만 있는 익명 앵커 기록 (역명은 분석 때 순번 매칭).
                // 로깅 중이 아니면 태그할 세션이 없다 — 빈 서비스가 남지 않도록 종료한다.
                if (!isRunning) { stopSelf(); return START_NOT_STICKY }

                val name = intent.getStringExtra(EXTRA_STATION_NAME)?.trim().orEmpty()
                if (name.isEmpty()) {
                    anchorSeq++
                    collector.pendingAnchor =
                        KakaoStationResolver.StationResult("stop_$anchorSeq", null, null)
                    lastCollectMs = System.currentTimeMillis()
                    doCollect("anchor")
                } else {
                    KakaoStationResolver.resolve(name) { result ->
                        if (isRunning) {
                            collector.pendingAnchor = result
                            lastCollectMs = System.currentTimeMillis()
                            doCollect("anchor")
                        }
                    }
                }
                return START_NOT_STICKY
            }
        }

        // 이미 로깅 중이면 중복 시작 요청을 무시한다 — tick 중복 등록과 세션 파일 교체 방지.
        if (isRunning) return START_NOT_STICKY

        intervalMs = intent.getLongExtra(EXTRA_INTERVAL, DEFAULT_INTERVAL)
        val activityTag    = intent.getStringExtra(EXTRA_ACTIVITY_TAG) ?: ""
        val probeDlEnabled = intent.getBooleanExtra(EXTRA_PROBE_DL, false)
        val probeUlEnabled = intent.getBooleanExtra(EXTRA_PROBE_UL, false)
        val speedTestMs    = intent.getLongExtra(EXTRA_SPEEDTEST_MS, 0L)
        val speed1s        = intent.getBooleanExtra(EXTRA_SPEED_1S, false)
        keepScreen         = intent.getBooleanExtra(EXTRA_KEEP_SCREEN, true)

        // Android 14+: 위치형 FGS는 위치 권한이 없으면 startForeground가 SecurityException을 던진다.
        // 앱이 죽지 않도록 잡아서 서비스를 정상 종료하되, 조용히 실패하면 사용자는 버튼이
        // 먹지 않는 것으로만 보이므로 이유를 알린다. 빈 CSV가 남지 않게 세션보다 먼저 시도한다.
        try {
            startForeground(NOTIF_ID, buildNotification("로깅 시작..."))
        } catch (e: Exception) {
            Toast.makeText(
                this,
                "로깅을 시작할 수 없습니다 (위치 권한을 '항상 허용'으로 설정해 주세요): ${e.message}",
                Toast.LENGTH_LONG
            ).show()
            stopSelf()
            return START_NOT_STICKY
        }

        collector.activityTag = activityTag
        activeFile  = csvLogger.startSession(activityTag)
        recordCount = 0
        anchorSeq   = 0
        lastRecord  = null
        screenRewakes = 0
        if (keepScreen && !receiverOn) {
            ContextCompat.registerReceiver(this, screenReceiver,
                IntentFilter().apply { addAction(Intent.ACTION_SCREEN_OFF); addAction(Intent.ACTION_SCREEN_ON) },
                ContextCompat.RECEIVER_NOT_EXPORTED)
            receiverOn = true
        }

        collector.startLocationUpdates()
        collector.startTelephonyListener()
        collector.startSensors()
        // 속도 측정 직전·직후에 행을 하나씩 더 남긴다 — 같은 구간의 RSRP·SINR과 속도를 짝짓기 위해.
        // 콜백은 측정 스레드에서 오므로 수집은 메인 스레드로 넘긴다. 정기 수집 간격과는 상관없이 기록한다.
        probe.onSpeedTestStart = {
            handler.post {
                if (!isRunning) return@post
                lastCollectMs = System.currentTimeMillis()
                doCollect("speedtest_start")
            }
        }
        probe.onSpeedTestDone = { result ->
            handler.post {
                if (!isRunning) return@post
                collector.pendingSpeedTest = result
                lastCollectMs = System.currentTimeMillis()
                // 측정 도중 셀이 바뀌었는지는 분석에서 이 행과 직전 speedtest_start 행의 serving_cell_id를 비교해 본다
                doCollect("speedtest")
            }
        }
        // RTT는 항상 측정(무시 가능한 트래픽), 지속 부하는 방향별 토글로 결정
        // 1초 연속 속도가 켜지면 정기 3초 측정은 돌리지 않는다 (같은 망을 두 다운로드가 나눠 쓰지 않도록)
        probe.start(intervalMs, probeDlEnabled, probeUlEnabled, if (speed1s) 0L else speedTestMs, speed1s)

        // 핸드오버 감지 시 즉시 추가 수집 (API 31+)
        // timer와 동시 발화 시 중복 방지: 마지막 수집으로부터 1초 미만이면 skip
        collector.onCellChangeDetected = {
            val now = System.currentTimeMillis()
            if (now - lastCollectMs >= 1_000L) {
                lastCollectMs = now
                doCollect("handover")
            }
        }

        // v1.5: 폰이 새 셀 정보를 줄 때마다 행을 쓴다 (정기 1초 행과 별도). 서빙 셀이 바뀐 것이면 핸드오버 행.
        // 콜백이 몰려도 행 사이는 최소 CELLINFO_MIN_GAP_MS — 같은 측정은 collector가 걸러서 두 번 오지 않는다.
        collector.onNewCellInfo = { handover ->
            val now = System.currentTimeMillis()
            if (isRunning && now - lastCollectMs >= CELLINFO_MIN_GAP_MS) {
                lastCollectMs = now
                doCollect(if (handover) "handover" else "cellinfo")
            }
        }

        collector.refreshCellInfo()      // 첫 행 전에 한 번 받아 둔다
        handler.post(tick)
        handler.postDelayed(cellRefresh, CELL_REFRESH_MS)
        isRunning = true
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        isRunning = false
        lastRecord = null
        probeStatus = ""
        handler.removeCallbacks(tick)
        handler.removeCallbacks(cellRefresh)
        handler.removeCallbacks(rewake)
        if (receiverOn) { runCatching { unregisterReceiver(screenReceiver) }; receiverOn = false }
        collector.onCellChangeDetected = null
        collector.onNewCellInfo = null
        probe.onSpeedTestStart = null
        probe.onSpeedTestDone = null
        probe.stop()
        collector.stopLocationUpdates()
        collector.stopTelephonyListener()
        collector.stopSensors()
        activeFile = csvLogger.saveAndClose()
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun buildNotification(text: String): Notification {
        val openIntent = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val stopIntent = PendingIntent.getService(
            this, 1,
            Intent(this, NetworkLoggingService::class.java).apply { action = ACTION_STOP },
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("네트워크 트래커")
            .setContentText(text)
            .setSmallIcon(android.R.drawable.stat_sys_upload)
            .setContentIntent(openIntent)
            .addAction(android.R.drawable.ic_menu_close_clear_cancel, "중지", stopIntent)
            .setOngoing(true)
            .build()
    }

    private fun updateNotification() {
        val mgr = getSystemService(NOTIFICATION_SERVICE) as NotificationManager
        val rtt = probe.lastRttMs?.let { " | RTT ${it}ms" } ?: " | RTT 실패"
        val dl  = probe.lastDlMbps?.let { " | DL ${"%.2f".format(java.util.Locale.US, it)}" } ?: ""
        val ul  = probe.lastUlMbps?.let { " / UL ${"%.2f".format(java.util.Locale.US, it)}Mbps" } ?: ""
        val used = if (probe.probeBytesUsed > 0) " (${probe.probeBytesUsed / 1_048_576}MB)" else ""
        val st = probe.lastSpeedTest?.mbps?.let { " | ST ${"%.1f".format(java.util.Locale.US, it)}Mbps" } ?: ""
        val s1 = probe.lastSpeed1sMbps?.let { " | 1초 ${"%.1f".format(java.util.Locale.US, it)}Mbps" } ?: ""
        val probeInfo = rtt + dl + ul + used + st + s1
        mgr.notify(NOTIF_ID, buildNotification("수집 중: ${recordCount}개$probeInfo"))
    }

    private fun createNotificationChannel() {
        val ch = NotificationChannel(CHANNEL_ID, "네트워크 트래커",
            NotificationManager.IMPORTANCE_LOW).apply {
            description = "네트워크 데이터 로깅 서비스"
            setShowBadge(false)
        }
        (getSystemService(NOTIFICATION_SERVICE) as NotificationManager).createNotificationChannel(ch)
    }
}
