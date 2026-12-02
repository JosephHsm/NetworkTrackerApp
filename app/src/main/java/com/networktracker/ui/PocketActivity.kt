package com.networktracker.ui

import android.graphics.Color
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.Gravity
import android.view.MotionEvent
import android.view.WindowManager
import android.widget.FrameLayout
import android.widget.TextView
import androidx.activity.OnBackPressedCallback
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import com.networktracker.service.NetworkLoggingService
import kotlin.random.Random

/**
 * v1.6 주머니 모드: 측정 중 화면을 켠 채로 검게 둔다.
 *
 * 안드로이드는 화면이 꺼지면 셀 정보를 10초에 한 번만 새로 준다 (켜짐 2초). 화면을 "켜진 상태"로 유지해야
 * 2초 간격이 유지되므로, 측정 중 화면이 꺼지면 서비스가 이 화면을 띄워 다시 켠다.
 * - 화면 전체 검정 + 최저 밝기 (OLED는 검은 화소가 거의 전기를 안 씀)
 * - 잠금 화면 위에 뜨고, 주머니 속 터치는 모두 먹는다 (뒤로 가기도 무시)
 * - 2초 길게 누르면 닫힌다. 측정이 끝나면 저절로 닫힌다.
 */
class PocketActivity : AppCompatActivity() {

    companion object {
        private const val HOLD_TO_EXIT_MS = 2_000L
        @Volatile var isShowing = false
    }

    private val handler = Handler(Looper.getMainLooper())
    private lateinit var root: FrameLayout
    private lateinit var label: TextView

    private val exitRunnable = Runnable { finish() }

    private val tick = object : Runnable {
        override fun run() {
            if (!NetworkLoggingService.isRunning) { finish(); return }
            label.text = "측정 중 · 기록 ${NetworkLoggingService.recordCount}개\n화면을 2초 길게 누르면 해제"
            // 같은 자리에 글자가 계속 있으면 화면에 자국이 남을 수 있어 조금씩 옮긴다
            if (root.width > 0 && label.width > 0) {
                label.x = Random.nextInt(0, maxOf(1, root.width - label.width)).toFloat()
                label.y = Random.nextInt(0, maxOf(1, root.height - label.height)).toFloat()
            }
            handler.postDelayed(this, 5_000L)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setShowWhenLocked(true)
        setTurnScreenOn(true)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        window.attributes = window.attributes.apply { screenBrightness = 0.01f }

        root = FrameLayout(this).apply { setBackgroundColor(Color.BLACK) }
        label = TextView(this).apply {
            setTextColor(Color.rgb(70, 70, 70))
            textSize = 13f
            gravity = Gravity.CENTER
        }
        root.addView(label, FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.WRAP_CONTENT, FrameLayout.LayoutParams.WRAP_CONTENT))
        setContentView(root)

        WindowCompat.setDecorFitsSystemWindows(window, false)
        WindowInsetsControllerCompat(window, root).apply {
            hide(WindowInsetsCompat.Type.systemBars())
            systemBarsBehavior = WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
        }

        // 주머니 속 터치: 모두 먹고, 2초 이상 누르고 있을 때만 닫는다
        root.setOnTouchListener { _, ev ->
            when (ev.actionMasked) {
                MotionEvent.ACTION_DOWN -> handler.postDelayed(exitRunnable, HOLD_TO_EXIT_MS)
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> handler.removeCallbacks(exitRunnable)
            }
            true
        }
        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() { /* 주머니 속 오작동 방지 — 무시 */ }
        })
    }

    override fun onResume() {
        super.onResume()
        isShowing = true
        handler.post(tick)
    }

    override fun onPause() {
        super.onPause()
        isShowing = false
        handler.removeCallbacks(tick)
        handler.removeCallbacks(exitRunnable)
    }
}
