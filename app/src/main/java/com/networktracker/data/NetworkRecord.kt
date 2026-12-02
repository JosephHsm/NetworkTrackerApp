package com.networktracker.data

import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

data class NetworkRecord(
    val timestamp: Long = System.currentTimeMillis(),
    val activity: String = "",               // ML 레이블: walking/subway/car/home 등

    val latitude: Double? = null,
    val longitude: Double? = null,
    val gpsAccuracyM: Float? = null,
    val gpsSpeedMs: Float? = null,
    val gpsBearing: Float? = null,
    val gpsAltitude: Double? = null,
    // 위치 소스 및 신선도 — 지하 구간 필터링에 사용
    // fused: GMS 융합(GPS+WiFi+기지국), gps/network: 폴백 LocationManager
    // stale_*: 60초 이상 갱신 없음 (GPS가 얼어붙은 상태)
    val locationSource: String = "none",
    val locationAgeS: Int? = null,

    val networkType: String = "UNKNOWN",
    val overrideNetworkType: String = "NONE",
    val generation: String = "UNKNOWN",
    val is5G: Boolean = false,
    val is5GActual: Boolean = false,
    val is5GDisplay: Boolean = false,
    val nrCellSeen: Boolean = false,
    val nrServingCellSeen: Boolean = false,

    val servingCellId: String = "",
    val servingPci: Int? = null,
    val servingFreqArfcn: Int? = null,
    val servingBandStr: String = "",
    val servingTac: Int? = null,
    val mcc: String = "",
    val mnc: String = "",

    val rsrp: Int? = null,
    val rsrq: Int? = null,
    val rssi: Int? = null,
    val sinrSnr: Int? = null,
    val signalLevel: Int? = null,
    val timingAdvanceLte: Int? = null,
    val csiRsrp: Int? = null,
    val csiRsrq: Int? = null,
    val csiSinr: Int? = null,

    // 전체 처리량 (Wi-Fi + 셀룰러 합산, TrafficStats.getTotalRx 기반)
    val rxSpeedBps: Long = 0L,
    val txSpeedBps: Long = 0L,
    // 셀룰러 전용 처리량 (TrafficStats.getMobileRx 기반 — 신호↔처리량 분석에 사용)
    val mobileRxSpeedBps: Long = 0L,
    val mobileTxSpeedBps: Long = 0L,
    val wifiActive: Boolean = false,         // Wi-Fi 연결 여부 (총 Rx/Tx 오염 판단)

    val neighborCount: Int = 0,
    val nrNeighborCount: Int = 0,
    val lteNeighborCount: Int = 0,
    // 이웃셀 최강 신호 요약 — JSON 파싱 없이 ML 피처로 직접 사용
    val bestNbrRsrp: Int? = null,
    val bestNbrPci: Int? = null,
    val bestNbrArfcn: Int? = null,

    val imuSpeedMs: Float? = null,
    val handoverDetected: Boolean = false,
    val pingPongDetected: Boolean = false,
    val collectTrigger: String = "periodic",     // "periodic"(5초) | "handover"(이벤트)
    val cellDurationS: Long = 0L,                // 현재 셀에 머문 시간 (초) — HO timing 예측
    val hoCount30s: Int = 0,                     // 최근 30초 핸드오버 횟수 — 이동성 지표
    val rsrpDelta: Int? = null,                  // RSRP 변화량 (이전 샘플 대비, HO시 null)
    val sinrDelta: Int? = null,                  // SINR 변화량
    val cellInfoAgeMs: Long? = null,             // allCellInfo 데이터 나이 (ms) — stale 필터링
    // 핸드오버 직전 셀 정보 — A3 이벤트 분석용 (이전 RSRP vs 이웃셀 RSRP 비교)
    val prevServingCellId: String = "",
    val prevRsrp: Int? = null,
    val prevRsrq: Int? = null,

    val neighborsJson: String = "[]",        // RSRP 내림차순 정렬됨

    // ── v1.1 확장 컬럼 ──────────────────────────────────────────────────────
    // 기압계 — 지하 진입/역간 이동 감지 (센서 없는 단말은 공백)
    val pressureHpa: Float? = null,
    // 능동 프로브: TCP connect RTT (8.8.8.8:53 → 1.1.1.1:443 → speed.cloudflare.com:443 중 처음 되는 대상, 셀룰러 바인딩) — HO 순간 지연 스파이크 관찰
    val rttMs: Int? = null,
    // 능동 프로브 지속 부하: 최근 1초 동안 실제로 받은/보낸 속도 (부하를 켜면 매 행 기록).
    // 목표는 0.48 Mbps(=60,000 B/s)로 일정하므로, 이 값이 목표에 못 미치는 구간이 곧 망이 못 따라온 구간이다.
    val probeDlMbps: Double? = null,
    val probeUlMbps: Double? = null,
    // Wi-Fi 스캔 — 지하철역 AP 핑거프린트 (사후 위치 복원용)
    val wifiApCount: Int? = null,
    val wifiScanAgeS: Int? = null,           // 스캔 결과 나이(초). 클수록 stale
    // 수동 역 태그 앵커 — collect_trigger="anchor" 행에만 기록
    val anchorStation: String = "",
    val anchorLat: Double? = null,
    val anchorLon: Double? = null,
    // Wi-Fi AP 상세 (RSSI 내림차순 상위 15개, JSON)
    val wifiScanJson: String = "",
    // 핸드오버 행에만: 직전 tick의 이웃셀 리스트 — A3 분석을 한 행으로
    val prevNeighborsJson: String = "",

    // ── v1.3 속도 측정(Speed Test) — collect_trigger="speedtest" 행에만 기록 ──────────
    // 페이싱 없이 3초 동안 받은 다운로드 속도(첫 0.5초 제외). 직전 "speedtest_start" 행과 짝을 이룬다.
    val speedtestDlMbps: Double? = null,
    val speedtestBytes: Long? = null,
    val speedtestMs: Long? = null,
    val speedtestTtfbMs: Long? = null,
    // 왜 쟀는가: "interval"(정기) | "handover"(셀이 바뀐 직후, 새 셀의 속도)
    val speedtestReason: String = "",

    // ── v1.4 핸드오버 행에만: prev_neighbors_json이 몇 ms 전에 측정된 목록인가 ──────
    // 1초 버퍼에서 왔으면 대개 1초 안쪽, 버퍼가 비어 직전 tick 목록을 썼으면 수 초.
    val prevNeighborsAgeMs: Long? = null,

    // ── v1.5 1초 연속 속도: 직전 1초 동안 페이싱 없는 다운로드로 받은 양 (Mbps), 매 행 ──────
    // 전송이 끊긴 1초(핸드오버 등)는 0. 기능이 꺼져 있거나 세션 한도에 닿으면 빈칸.
    val speed1sMbps: Double? = null,

    // ── v1.6 행을 쓸 때 화면이 켜져 있었나 (PowerManager.isInteractive) ──────
    // 안드로이드는 화면이 꺼지면 셀 정보를 10초에 한 번만 새로 준다 (켜짐 2초). 분석에서 구간을 가르는 데 쓴다.
    val screenOn: Boolean? = null
) {
    fun toCsvRow(): String {
        val dt           = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date(timestamp))
        val rxMbps       = rxSpeedBps       * 8.0 / 1_000_000.0
        val txMbps       = txSpeedBps       * 8.0 / 1_000_000.0
        val mobileRxMbps = mobileRxSpeedBps * 8.0 / 1_000_000.0
        val mobileTxMbps = mobileTxSpeedBps * 8.0 / 1_000_000.0
        val escapedNbr   = neighborsJson.replace("\"", "\"\"")
        val escapedWifi  = wifiScanJson.replace("\"", "\"\"")
        val escapedPrvNb = prevNeighborsJson.replace("\"", "\"\"")
        return buildString {
            append(timestamp);                            append(',')
            append(dt);                                   append(',')
            append(activity);                             append(',')
            append(latitude          ?: "");              append(',')
            append(longitude         ?: "");              append(',')
            append(gpsAccuracyM      ?: "");              append(',')
            append(gpsSpeedMs        ?: "");              append(',')
            append(gpsBearing        ?: "");              append(',')
            append(gpsAltitude       ?: "");              append(',')
            append(locationSource);                       append(',')
            append(locationAgeS      ?: "");              append(',')
            append(networkType);                          append(',')
            append(overrideNetworkType);                  append(',')
            append(generation);                           append(',')
            append(is5G);                                 append(',')
            append(is5GActual);                           append(',')
            append(is5GDisplay);                          append(',')
            append(nrCellSeen);                           append(',')
            append(nrServingCellSeen);                    append(',')
            append(servingCellId);                        append(',')
            append(servingPci        ?: "");              append(',')
            append(servingFreqArfcn  ?: "");              append(',')
            append(servingBandStr);                       append(',')
            append(servingTac        ?: "");              append(',')
            append(mcc);                                  append(',')
            append(mnc);                                  append(',')
            append(rsrp              ?: "");              append(',')
            append(rsrq              ?: "");              append(',')
            append(rssi              ?: "");              append(',')
            append(sinrSnr           ?: "");              append(',')
            append(signalLevel       ?: "");              append(',')
            append(timingAdvanceLte  ?: "");              append(',')
            append(csiRsrp           ?: "");              append(',')
            append(csiRsrq           ?: "");              append(',')
            append(csiSinr           ?: "");              append(',')
            append(rxSpeedBps);                           append(',')
            append(txSpeedBps);                           append(',')
            append(fmt("%.4f", rxMbps));                  append(',')
            append(fmt("%.4f", txMbps));                  append(',')
            append(mobileRxSpeedBps);                     append(',')
            append(mobileTxSpeedBps);                     append(',')
            append(fmt("%.4f", mobileRxMbps));            append(',')
            append(fmt("%.4f", mobileTxMbps));            append(',')
            append(wifiActive);                           append(',')
            append(neighborCount);                        append(',')
            append(nrNeighborCount);                      append(',')
            append(lteNeighborCount);                     append(',')
            append(bestNbrRsrp        ?: "");             append(',')
            append(bestNbrPci         ?: "");             append(',')
            append(bestNbrArfcn       ?: "");             append(',')
            append(imuSpeedMs         ?: "");             append(',')
            append(handoverDetected);                     append(',')
            append(pingPongDetected);                     append(',')
            append(collectTrigger);                       append(',')
            append(cellDurationS);                        append(',')
            append(hoCount30s);                           append(',')
            append(rsrpDelta          ?: "");             append(',')
            append(sinrDelta          ?: "");             append(',')
            append(cellInfoAgeMs      ?: "");             append(',')
            append(prevServingCellId);                    append(',')
            append(prevRsrp           ?: "");             append(',')
            append(prevRsrq           ?: "");             append(',')
            append('"'); append(escapedNbr); append('"'); append(',')
            append(pressureHpa       ?: "");              append(',')
            append(rttMs             ?: "");              append(',')
            append(probeDlMbps?.let { fmt("%.3f", it) } ?: ""); append(',')
            append(probeUlMbps?.let { fmt("%.3f", it) } ?: ""); append(',')
            append(wifiApCount       ?: "");              append(',')
            append(wifiScanAgeS      ?: "");              append(',')
            append(anchorStation.replace(',', ' '));      append(',')
            append(anchorLat         ?: "");              append(',')
            append(anchorLon         ?: "");              append(',')
            append('"'); append(escapedWifi); append('"'); append(',')
            append('"'); append(escapedPrvNb); append('"'); append(',')
            append(speedtestDlMbps?.let { fmt("%.3f", it) } ?: ""); append(',')
            append(speedtestBytes    ?: "");              append(',')
            append(speedtestMs       ?: "");              append(',')
            append(speedtestTtfbMs   ?: "");              append(',')
            append(speedtestReason);                      append(',')
            append(prevNeighborsAgeMs ?: "");             append(',')
            append(speed1sMbps?.let { fmt("%.3f", it) } ?: ""); append(',')
            append(screenOn ?: "")
        }
    }

    /** CSV 숫자는 항상 Locale.US — 기기 로케일이 소수점을 ','로 쓰면 컬럼이 밀린다. */
    private fun fmt(pattern: String, value: Double) = String.format(Locale.US, pattern, value)

    companion object {
        const val CSV_HEADER =
            "timestamp,datetime,activity," +
            "latitude,longitude,gps_accuracy_m,gps_speed_ms,gps_bearing_deg,gps_altitude_m," +
            "location_source,location_age_s," +
            "network_type,override_network_type,generation," +
            "is_5g,is_5g_actual,is_5g_display,nr_cell_seen,nr_serving_cell_seen," +
            "serving_cell_id,serving_pci,serving_freq_arfcn,serving_band,serving_tac,mcc,mnc," +
            "rsrp_dbm,rsrq_db,rssi_dbm,sinr_snr_db,signal_level," +
            "timing_advance_lte,csi_rsrp_dbm,csi_rsrq_db,csi_sinr_db," +
            "rx_speed_Bps,tx_speed_Bps,rx_bitrate_Mbps,tx_bitrate_Mbps," +
            "mobile_rx_speed_Bps,mobile_tx_speed_Bps,mobile_rx_bitrate_Mbps,mobile_tx_bitrate_Mbps," +
            "wifi_active," +
            "neighbor_count,nr_neighbor_count,lte_neighbor_count," +
            "best_nbr_rsrp_dbm,best_nbr_pci,best_nbr_arfcn," +
            "imu_speed_ms,handover_detected,ping_pong_detected," +
            "collect_trigger,cell_duration_s,ho_count_30s,rsrp_delta,sinr_delta,cell_info_age_ms," +
            "prev_serving_cell_id,prev_rsrp_dbm,prev_rsrq_db," +
            "neighbors_json," +
            "pressure_hpa,rtt_ms,probe_dl_mbps,probe_ul_mbps," +
            "wifi_ap_count,wifi_scan_age_s," +
            "anchor_station,anchor_lat,anchor_lon," +
            "wifi_scan_json,prev_neighbors_json," +
            "speedtest_dl_mbps,speedtest_bytes,speedtest_ms,speedtest_ttfb_ms,speedtest_reason," +
            "prev_neighbors_age_ms," +
            "speed_1s_mbps," +
            "screen_on"
    }
}
