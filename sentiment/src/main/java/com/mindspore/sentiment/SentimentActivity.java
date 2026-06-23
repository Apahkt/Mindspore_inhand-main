package com.mindspore.sentiment;

import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.util.Log;
import android.view.Menu;
import android.view.MenuItem;
import android.view.View;
import android.widget.EditText;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.Nullable;
import androidx.appcompat.app.AppCompatActivity;
import androidx.appcompat.widget.Toolbar;

import com.alibaba.android.arouter.facade.annotation.Route;
import com.mindspore.common.utils.Utils;
import com.mindspore.common.config.MSLinkUtils;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;

@Route(path = "/sentiment/SentimentActivity")
public class SentimentActivity extends AppCompatActivity {

    private static final String TAG = "SentimentAct";
    private static final int RC_PICK_MODEL = 1;

    private EditText etInput;
    private TextView tvEmoji, tvLabel, tvScore;
    private SentimentEngine engine;
    private boolean isAnalyzing = false;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_sentiment);

        etInput = findViewById(R.id.et_input);
        tvEmoji = findViewById(R.id.tv_result_emoji);
        tvLabel = findViewById(R.id.tv_result_label);
        tvScore = findViewById(R.id.tv_result_score);

        Toolbar toolbar = findViewById(R.id.toolbar);
        setSupportActionBar(toolbar);
        toolbar.setNavigationOnClickListener(v -> finish());

        engine = new SentimentEngine(this);
    }

    @Override
    public boolean onCreateOptionsMenu(Menu menu) {
        getMenuInflater().inflate(R.menu.menu_setting_app, menu);
        return true;
    }

    @Override
    public boolean onOptionsItemSelected(MenuItem item) {
        if (item.getItemId() == R.id.item_help) {
            Toast.makeText(this, "输入文本,系统分析情感倾向(正面/负面/中性)", Toast.LENGTH_LONG).show();
        } else if (item.getItemId() == R.id.item_more) {
            Utils.openBrowser(this, MSLinkUtils.HELP_STYLE_TRANSFER);
        }
        return super.onOptionsItemSelected(item);
    }

    public void onClickAnalyzeText(View view) {
        String text = etInput.getText().toString().trim();
        if (text.isEmpty()) { Toast.makeText(this, "请输入文本", Toast.LENGTH_SHORT).show(); return; }
        if (isAnalyzing) return;
        isAnalyzing = true;
        tvEmoji.setVisibility(View.GONE);
        tvLabel.setText("分析中…"); tvLabel.setVisibility(View.VISIBLE);
        tvScore.setVisibility(View.GONE);
        analyze(text);
    }

    public void onClickPickModel(View view) {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("*/*");
        startActivityForResult(intent, RC_PICK_MODEL);
    }

    private void analyze(String text) {
        new Thread(() -> {
            try {
                int ruleIdx = engine.classify(text);
                int modelIdx = -1;
                try { modelIdx = engine.isModelReady() ? engine.predict(engine.extractFeatures(text)) : -1; } catch (Exception ignored) {}
                int idx = (modelIdx >= 0 && modelIdx < 3) ? modelIdx : ruleIdx;
                String label = SentimentEngine.LABELS[idx];
                String emoji = "正面".equals(label) ? "😊" : "负面".equals(label) ? "😞" : "😐";
                String src = (modelIdx >= 0) ? "AI模型" : "关键词分析";
                int len = Math.min(text.length(), 500);

                runOnUiThread(() -> {
                    tvEmoji.setText(emoji); tvEmoji.setVisibility(View.VISIBLE);
                    tvLabel.setText(label); tvLabel.setVisibility(View.VISIBLE);
                    tvScore.setText(src + " | " + len + "字");
                    tvScore.setVisibility(View.VISIBLE);
                    isAnalyzing = false;
                });
            } catch (Exception e) {
                Log.e(TAG, "analyze failed", e);
                runOnUiThread(() -> {
                    tvLabel.setText("分析出错，请重试");
                    tvLabel.setVisibility(View.VISIBLE);
                    isAnalyzing = false;
                });
            }
        }).start();
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, @Nullable Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode != RESULT_OK || data == null || data.getData() == null) return;

        if (requestCode == RC_PICK_MODEL) {
            File dst = new File(getFilesDir(), "custom_sentiment.ms");
            try (InputStream in = getContentResolver().openInputStream(data.getData());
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
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        engine.release();
    }
}
