package com.mindspore.derain;

import android.content.ContentResolver;
import android.content.ContentValues;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.provider.MediaStore;
import android.util.Log;
import android.view.Menu;
import android.view.MenuItem;
import android.view.View;
import android.widget.ImageView;
import android.widget.ProgressBar;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.Nullable;
import androidx.appcompat.app.AppCompatActivity;
import androidx.appcompat.widget.Toolbar;

import com.alibaba.android.arouter.facade.annotation.Route;
import com.bumptech.glide.Glide;
import com.mindspore.common.utils.Utils;
import com.mindspore.common.config.MSLinkUtils;
import com.mindspore.customview.dialog.NoticeDialog;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;

@Route(path = "/derain/DerainActivity")
public class DerainActivity extends AppCompatActivity {

    private static final String TAG = "DerainAct";
    private static final int RC_CHOOSE_PHOTO = 1;
    private static final int RC_PICK_MODEL = 2;

    private ImageView imgBefore, imgAfter;
    private TextView labelAfter;
    private ProgressBar progressBar;
    private Bitmap originBitmap, resultBitmap;
    private DerainEngine engine;
    private boolean isRunning = false;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_derain);

        imgBefore = findViewById(R.id.img_before);
        imgAfter = findViewById(R.id.img_after);
        labelAfter = findViewById(R.id.label_after);
        progressBar = findViewById(R.id.progress);

        Toolbar toolbar = findViewById(R.id.derain_toolbar);
        setSupportActionBar(toolbar);
        toolbar.setNavigationOnClickListener(v -> finish());
        engine = new DerainEngine(this);
    }

    @Override
    public boolean onCreateOptionsMenu(Menu menu) {
        getMenuInflater().inflate(R.menu.menu_setting_app, menu);
        return true;
    }

    @Override
    public boolean onOptionsItemSelected(MenuItem item) {
        int id = item.getItemId();
        if (id == R.id.item_help) {
            showHelp();
        } else if (id == R.id.item_more) {
            Utils.openBrowser(this, MSLinkUtils.HELP_STYLE_TRANSFER);
        }
        return super.onOptionsItemSelected(item);
    }

    private void showHelp() {
        NoticeDialog d = new NoticeDialog(this);
        d.setTitleString("帮助");
        d.setContentString("选择有雾霾的照片,系统通过暗通道先验(DCP)算法去除雾霾。\n\n算法原理:\n1. 计算暗通道图(局部最小值)\n2. 估计大气光值A\n3. 估计透射率图t(x)\n4. 引导滤波优化透射率\n5. 恢复无雾图像\n\n处理全程在手机本地完成。");
        d.setYesOnclickListener(() -> d.dismiss());
        d.show();
    }

    public void onClickSelectImage(View view) {
        Intent intent = new Intent(Intent.ACTION_PICK, null);
        intent.setDataAndType(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, "image/*");
        startActivityForResult(intent, RC_CHOOSE_PHOTO);
    }

    public void onClickPickModel(View view) {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("*/*");
        startActivityForResult(intent, RC_PICK_MODEL);
    }

    public void onClickDerain(View view) {
        if (originBitmap == null) {
            Toast.makeText(this, "请先选择图片", Toast.LENGTH_SHORT).show();
            return;
        }
        if (isRunning) {
            Toast.makeText(this, "正在处理中…", Toast.LENGTH_SHORT).show();
            return;
        }
        isRunning = true;
        progressBar.setVisibility(View.VISIBLE);

        // Custom model mode
        if (engine.isModelReady()) {
            new Thread(() -> {
                long t0 = System.currentTimeMillis();
                resultBitmap = engine.runModel(originBitmap);
                long elapsed = System.currentTimeMillis() - t0;
                runOnUiThread(() -> {
                    progressBar.setVisibility(View.INVISIBLE);
                    isRunning = false;
                    if (resultBitmap != null) {
                        Glide.with(this).load(resultBitmap).into(imgAfter);
                        imgAfter.setVisibility(View.VISIBLE);
                        labelAfter.setText("自定义模型效果");
                        labelAfter.setVisibility(View.VISIBLE);
                        Toast.makeText(this, "模型推理完成 (" + elapsed + "ms)", Toast.LENGTH_SHORT).show();
                    } else {
                        Toast.makeText(this, "模型推理失败", Toast.LENGTH_SHORT).show();
                    }
                });
            }).start();
            return;
        }

        // Default DCP dehaze mode
        new Thread(() -> {
            long t0 = System.currentTimeMillis();
            resultBitmap = DerainEngine.dehaze(originBitmap);
            long elapsed = System.currentTimeMillis() - t0;
            runOnUiThread(() -> {
                progressBar.setVisibility(View.INVISIBLE);
                isRunning = false;
                Glide.with(this).load(resultBitmap).into(imgAfter);
                imgAfter.setVisibility(View.VISIBLE);
                labelAfter.setVisibility(View.VISIBLE);
                Toast.makeText(this, "去雾完成 (" + elapsed + "ms)", Toast.LENGTH_SHORT).show();
            });
        }).start();
    }

    public void onClickSave(View view) {
        if (resultBitmap == null) {
            Toast.makeText(this, "请先完成去雨处理", Toast.LENGTH_SHORT).show();
            return;
        }
        saveToAlbum(resultBitmap);
        Toast.makeText(this, "已保存到相册", Toast.LENGTH_SHORT).show();
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, @Nullable Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == RC_CHOOSE_PHOTO && data != null && data.getData() != null) {
            loadImage(data.getData());
        } else if (requestCode == RC_PICK_MODEL && data != null && data.getData() != null) {
            loadCustomModel(data.getData());
        }
    }

    private void loadCustomModel(Uri uri) {
        File dst = new File(getFilesDir(), "custom_dehaze.ms");
        try (InputStream in = getContentResolver().openInputStream(uri);
             OutputStream out = new FileOutputStream(dst)) {
            byte[] buf = new byte[8*1024]; int n;
            while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
            boolean ok = engine.loadModel(dst.getAbsolutePath());
            Toast.makeText(this, ok ? "模型加载成功" : "模型加载失败", Toast.LENGTH_SHORT).show();
        } catch (Exception e) {
            Log.e(TAG, "加载模型失败", e);
            Toast.makeText(this, "模型加载失败", Toast.LENGTH_SHORT).show();
        }
    }

    private void loadImage(Uri uri) {
        try {
            InputStream is = getContentResolver().openInputStream(uri);
            BitmapFactory.Options opts = new BitmapFactory.Options();
            opts.inJustDecodeBounds = true;
            BitmapFactory.decodeStream(is, null, opts);
            is.close();

            int sampleSize = 1;
            int maxDim = Math.max(opts.outWidth, opts.outHeight);
            if (maxDim > 1200) sampleSize = maxDim / 600;

            opts = new BitmapFactory.Options();
            opts.inSampleSize = sampleSize;
            is = getContentResolver().openInputStream(uri);
            originBitmap = BitmapFactory.decodeStream(is, null, opts);
            is.close();

            Glide.with(this).load(originBitmap).into(imgBefore);
            Glide.with(this).clear(imgAfter);
            imgAfter.setVisibility(View.GONE);
            labelAfter.setVisibility(View.GONE);
            resultBitmap = null;
        } catch (Exception e) {
            Log.e(TAG, "加载失败", e);
            Toast.makeText(this, "加载图片失败", Toast.LENGTH_SHORT).show();
        }
    }

    private void saveToAlbum(Bitmap bitmap) {
        ContentResolver resolver = getContentResolver();
        ContentValues values = new ContentValues();
        values.put(MediaStore.Images.Media.DISPLAY_NAME, "Derain_" + System.currentTimeMillis() + ".jpg");
        values.put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg");
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            values.put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/MindSpore");
            values.put(MediaStore.Images.Media.IS_PENDING, 1);
        }
        Uri uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values);
        if (uri != null) {
            try (OutputStream os = resolver.openOutputStream(uri)) {
                if (os != null) bitmap.compress(Bitmap.CompressFormat.JPEG, 95, os);
            } catch (Exception e) {
                Log.e(TAG, "保存失败", e);
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                values.clear();
                values.put(MediaStore.Images.Media.IS_PENDING, 0);
                resolver.update(uri, values, null, null);
            }
        }
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (originBitmap != null) originBitmap.recycle();
        if (resultBitmap != null) resultBitmap.recycle();
    }
}
