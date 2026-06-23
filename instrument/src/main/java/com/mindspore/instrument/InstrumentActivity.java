package com.mindspore.instrument;

import android.content.Intent;
import android.media.MediaPlayer;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;
import android.view.Menu;
import android.view.MenuItem;
import android.view.View;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.SeekBar;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.Nullable;
import androidx.appcompat.app.AppCompatActivity;
import androidx.appcompat.widget.Toolbar;

import com.alibaba.android.arouter.facade.annotation.Route;
import com.mindspore.common.utils.Utils;
import com.mindspore.common.config.MSLinkUtils;
import com.mindspore.customview.dialog.NoticeDialog;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;

@Route(path = "/instrument/InstrumentActivity")
public class InstrumentActivity extends AppCompatActivity {

    private static final String TAG = "InstrumentAct";
    private static final int RC_PICK_AUDIO = 1;
    private static final int RC_PICK_MODEL = 2;
    private static final int SEEK_MAX = 1000;

    private TextView tvStatus, tvResult, tvDetail, tvFeatures;
    private TextView tvFileName, tvTimeStart, tvTimeTotal;
    private Button btnSelect, btnPreview, btnAnalyze;
    private LinearLayout layoutTimePicker;
    private SeekBar seekBar;

    private InstrumentEngine engine;
    private Uri currentAudioUri;
    private float audioDuration;
    private float selectedStartSec;
    private boolean isRunning = false;
    private MediaPlayer mediaPlayer;
    private Handler handler = new Handler(Looper.getMainLooper());

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_instrument);

        tvStatus = findViewById(R.id.tv_status);
        tvResult = findViewById(R.id.tv_result);
        tvDetail = findViewById(R.id.tv_detail);
        tvFeatures = findViewById(R.id.tv_features);
        tvFileName = findViewById(R.id.tv_file_name);
        tvTimeStart = findViewById(R.id.tv_time_start);
        tvTimeTotal = findViewById(R.id.tv_time_total);
        btnSelect = findViewById(R.id.btn_select);
        btnPreview = findViewById(R.id.btn_preview);
        btnAnalyze = findViewById(R.id.btn_analyze);
        layoutTimePicker = findViewById(R.id.layout_time_picker);
        seekBar = findViewById(R.id.seekbar_start);

        Toolbar toolbar = findViewById(R.id.instrument_toolbar);
        setSupportActionBar(toolbar);
        toolbar.setNavigationOnClickListener(v -> finish());

        engine = new InstrumentEngine(this);
        tvStatus.setText(engine.isModelReady()
                ? "模型已就绪, 选择音频文件 → 拖动滑块 → 开始分析"
                : "(无模型) 选择音频文件 → 拖动滑块 → 开始分析");

        seekBar.setMax(SEEK_MAX);
        seekBar.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            public void onProgressChanged(SeekBar sb, int progress, boolean fromUser) {
                selectedStartSec = progress * (audioDuration - 2f) / SEEK_MAX;
                updateTimeLabels();
            }
            public void onStartTrackingTouch(SeekBar sb) {}
            public void onStopTrackingTouch(SeekBar sb) {}
        });
    }

    @Override
    public boolean onCreateOptionsMenu(Menu menu) {
        getMenuInflater().inflate(R.menu.menu_setting_app, menu);
        return true;
    }

    @Override
    public boolean onOptionsItemSelected(MenuItem item) {
        int id = item.getItemId();
        if (id == R.id.item_help) showHelp();
        else if (id == R.id.item_more) Utils.openBrowser(this, MSLinkUtils.HELP_STYLE_TRANSFER);
        return super.onOptionsItemSelected(item);
    }

    private void showHelp() {
        NoticeDialog d = new NoticeDialog(this);
        d.setTitleString("帮助");
        d.setContentString("1. 点击\"选择音频\"选取手机本地音频文件\n2. 拖动滑块选择2秒分析的起始位置\n3. 点击\"开始分析\"\n4. 系统提取音频特征并给出乐器识别结果\n\n也可加载自定义.ms模型进行AI识别。");
        d.setYesOnclickListener(() -> d.dismiss());
        d.show();
    }

    public void onClickSelectAudio(View view) {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("audio/*");
        startActivityForResult(intent, RC_PICK_AUDIO);
    }

    public void onClickPreview(View view) {
        if (currentAudioUri == null) return;
        stopPreview();
        try {
            mediaPlayer = new MediaPlayer();
            mediaPlayer.setDataSource(this, currentAudioUri);
            mediaPlayer.setOnPreparedListener(mp -> {
                mp.seekTo((int)(selectedStartSec * 1000));
                mp.start();
                btnPreview.setText("播放中…");
                btnPreview.setEnabled(false);
                // 2秒后自动停止
                handler.postDelayed(() -> {
                    stopPreview();
                }, 2100);
            });
            mediaPlayer.prepareAsync();
        } catch (Exception e) {
            Log.e(TAG, "Preview failed", e);
            Toast.makeText(this, "预览失败", Toast.LENGTH_SHORT).show();
        }
    }

    private void stopPreview() {
        handler.removeCallbacksAndMessages(null);
        if (mediaPlayer != null) {
            try {
                if (mediaPlayer.isPlaying()) mediaPlayer.stop();
                mediaPlayer.release();
            } catch (Exception ignored) {}
            mediaPlayer = null;
        }
        btnPreview.setText("预览");
        btnPreview.setEnabled(true);
    }

    public void onClickAnalyze(View view) {
        if (isRunning || currentAudioUri == null) return;
        runAnalysis(selectedStartSec);
    }

    public void onClickPickModel(View view) {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("*/*");
        startActivityForResult(intent, RC_PICK_MODEL);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, @Nullable Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode != RESULT_OK || data == null || data.getData() == null) return;

        if (requestCode == RC_PICK_AUDIO) {
            onAudioSelected(data.getData());
        } else if (requestCode == RC_PICK_MODEL) {
            loadCustomModel(data.getData());
        }
    }

    private void onAudioSelected(Uri uri) {
        currentAudioUri = uri;
        // 获取文件名
        String name = "音频文件";
        try {
            String[] proj = {android.provider.OpenableColumns.DISPLAY_NAME};
            android.database.Cursor c = getContentResolver().query(uri, proj, null, null, null);
            if (c != null) { c.moveToFirst(); name = c.getString(0); c.close(); }
        } catch (Exception ignored) {}

        // 获取时长
        audioDuration = engine.getDuration(uri);
        if (audioDuration < 2f) {
            Toast.makeText(this, "音频太短, 至少需要2秒", Toast.LENGTH_SHORT).show();
            return;
        }

        // 显示时间选择面板
        selectedStartSec = (audioDuration - 2f) / 2f;  // 默认从中间开始
        seekBar.setProgress(SEEK_MAX / 2);
        tvFileName.setText(name);
        tvTimeTotal.setText(String.format("%.1fs", audioDuration));
        updateTimeLabels();
        layoutTimePicker.setVisibility(View.VISIBLE);
        btnSelect.setText("重新选择");
        tvStatus.setText("拖动滑块选择起始位置，然后点击\"开始分析\"");
        tvResult.setVisibility(View.GONE);
        tvDetail.setVisibility(View.GONE);
        tvFeatures.setVisibility(View.GONE);
    }

    private void updateTimeLabels() {
        tvTimeStart.setText(String.format("%.1fs", selectedStartSec));
    }

    private void runAnalysis(float startSec) {
        isRunning = true;
        btnAnalyze.setText("分析中…");
        btnAnalyze.setEnabled(false);
        btnSelect.setEnabled(false);
        seekBar.setEnabled(false);
        tvResult.setVisibility(View.GONE);
        tvDetail.setVisibility(View.GONE);
        tvFeatures.setVisibility(View.GONE);
        tvStatus.setText("正在分析音频…");

        new Thread(() -> {
            InstrumentEngine.AudioFeatures af = engine.extractFromFile(currentAudioUri, startSec);
            runOnUiThread(() -> {
                isRunning = false;
                btnAnalyze.setText("开始分析");
                btnAnalyze.setEnabled(true);
                btnSelect.setEnabled(true);
                seekBar.setEnabled(true);
                tvStatus.setText("拖动滑块选择起始位置，然后点击\"开始分析\"");

                if (af == null || af.rms < 10) {
                    Toast.makeText(this, "音频解码失败或信号太弱", Toast.LENGTH_SHORT).show();
                    return;
                }

                String result;
                if (engine.isModelReady()) {
                    int idx = engine.runModel(af.melFeatures);
                    result = (idx >= 0 && idx < InstrumentEngine.INSTRUMENTS.length)
                            ? InstrumentEngine.INSTRUMENTS[idx] + " (AI识别)"
                            : classify(af);
                } else {
                    result = classify(af);
                }

                String detail = String.format(
                        "基频: %.0f Hz | 过零率: %.4f | 能量: %.1f",
                        af.pitchHz, af.zeroCrossRate, af.rms);
                String feat = String.format(
                        "起始: %.1fs | 基频: %.0f Hz | 过零率: %.4f | 梅尔特征: %d维",
                        startSec, af.pitchHz, af.zeroCrossRate, af.melFeatures.length);

                tvResult.setText(result);
                tvResult.setVisibility(View.VISIBLE);
                tvDetail.setText(detail);
                tvDetail.setVisibility(View.VISIBLE);
                tvFeatures.setText(feat);
                tvFeatures.setVisibility(View.VISIBLE);
            });
        }).start();
    }

    private String classify(InstrumentEngine.AudioFeatures af) {
        float p = af.pitchHz;
        if (p < 0) return "打击乐器 (鼓/镲)";
        if (p < 150) return "低音乐器 (大提琴/贝斯)";
        if (p < 300) return "中音乐器 (吉他/萨克斯)";
        if (p < 600) return "中高音乐器 (小提琴/小号)";
        if (p < 1500) return "高音乐器 (长笛/钢琴)";
        return "极高音乐器 (短笛)";
    }

    private void loadCustomModel(Uri uri) {
        File dst = new File(getFilesDir(), "custom_instrument.ms");
        try (InputStream in = getContentResolver().openInputStream(uri);
             OutputStream out = new FileOutputStream(dst)) {
            byte[] buf = new byte[8*1024]; int n;
            while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
            boolean ok = engine.loadModel(dst.getAbsolutePath());
            Toast.makeText(this, ok ? "模型加载成功" : "模型加载失败", Toast.LENGTH_SHORT).show();
        } catch (Exception e) {
            Log.e(TAG, "Load model failed", e);
            Toast.makeText(this, "模型加载失败", Toast.LENGTH_SHORT).show();
        }
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        stopPreview();
        engine.release();
    }
}
