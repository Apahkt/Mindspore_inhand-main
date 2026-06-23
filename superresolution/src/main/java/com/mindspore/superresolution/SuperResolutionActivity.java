package com.mindspore.superresolution;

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
import androidx.core.content.FileProvider;

import com.alibaba.android.arouter.facade.annotation.Route;
import com.bumptech.glide.Glide;
import com.huawei.hmf.tasks.Task;
import com.huawei.hms.mlsdk.MLAnalyzerFactory;
import com.huawei.hms.mlsdk.common.MLFrame;
import com.huawei.hms.mlsdk.imgseg.MLImageSegmentation;
import com.huawei.hms.mlsdk.imgseg.MLImageSegmentationAnalyzer;
import com.huawei.hms.mlsdk.imgseg.MLImageSegmentationScene;
import com.huawei.hms.mlsdk.imgseg.MLImageSegmentationSetting;
import com.mindspore.common.utils.Utils;
import com.mindspore.common.config.MSLinkUtils;
import com.mindspore.customview.dialog.NoticeDialog;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;

@Route(path = "/superresolution/SuperResolutionActivity")
public class SuperResolutionActivity extends AppCompatActivity {

    private static final String TAG = "BgBlurAct";
    private static final int RC_CHOOSE_PHOTO = 1;
    private static final int RC_TAKE_PHOTO = 2;
    private static final int RC_PICK_MODEL = 3;
    private static final int BLUR_RADIUS = 25;

    private ImageView imgBefore, imgAfter;
    private TextView labelAfter;
    private ProgressBar progressBar;
    private Uri photoUri;

    private Bitmap originBitmap, resultBitmap;
    private MLImageSegmentationAnalyzer analyzer;
    private SuperResolutionEngine srEngine;
    private boolean isRunning = false;
    private NoticeDialog noticeDialog;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_super_resolution);

        imgBefore = findViewById(R.id.img_before);
        imgAfter = findViewById(R.id.img_after);
        labelAfter = findViewById(R.id.label_after);
        progressBar = findViewById(R.id.progress);

        Toolbar toolbar = findViewById(R.id.super_resolution_toolbar);
        setSupportActionBar(toolbar);
        toolbar.setNavigationOnClickListener(v -> finish());

        srEngine = new SuperResolutionEngine(this);
        initAnalyzer();
    }

    private void initAnalyzer() {
        MLImageSegmentationSetting setting = new MLImageSegmentationSetting.Factory()
                .setExact(true)
                .setScene(MLImageSegmentationScene.FOREGROUND_ONLY)
                .setAnalyzerType(MLImageSegmentationSetting.BODY_SEG)
                .create();
        analyzer = MLAnalyzerFactory.getInstance().getImageSegmentationAnalyzer(setting);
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
            showHelpDialog();
        } else if (id == R.id.item_more) {
            Utils.openBrowser(this, MSLinkUtils.HELP_STYLE_TRANSFER);
        }
        return super.onOptionsItemSelected(item);
    }

    private void showHelpDialog() {
        noticeDialog = new NoticeDialog(this);
        noticeDialog.setTitleString("帮助");
        noticeDialog.setContentString("选择一张包含人物的照片，系统将自动识别人物并虚化背景。\n\n适用于人像、半身照、全身照等场景。处理全程在手机本地完成，无需联网。");
        noticeDialog.setYesOnclickListener(() -> noticeDialog.dismiss());
        noticeDialog.show();
    }

    public void onClickSelectImage(View view) {
        Intent intent = new Intent(Intent.ACTION_PICK, null);
        intent.setDataAndType(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, "image/*");
        startActivityForResult(intent, RC_CHOOSE_PHOTO);
    }

    public void onClickTakePhoto(View view) {
        Intent intent = new Intent(MediaStore.ACTION_IMAGE_CAPTURE);
        String path = Environment.getExternalStorageDirectory() + File.separator + "blur_photo.jpg";
        photoUri = FileProvider.getUriForFile(this,
                getApplicationContext().getPackageName() + ".fileprovider",
                new File(path));
        intent.putExtra(MediaStore.EXTRA_OUTPUT, photoUri);
        startActivityForResult(intent, RC_TAKE_PHOTO);
    }

    public void onClickPickModel(View view) {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("*/*");
        startActivityForResult(intent, RC_PICK_MODEL);
    }

    public void onClickStartSR(View view) {
        if (originBitmap == null) {
            Toast.makeText(this, "请先选择一张图片", Toast.LENGTH_SHORT).show();
            return;
        }
        if (isRunning) {
            Toast.makeText(this, "正在处理中，请稍候…", Toast.LENGTH_SHORT).show();
            return;
        }

        // Custom model mode
        if (srEngine.isModelReady()) {
            isRunning = true;
            progressBar.setVisibility(View.VISIBLE);
            new Thread(() -> {
                resultBitmap = srEngine.runModel(originBitmap);
                runOnUiThread(() -> {
                    progressBar.setVisibility(View.INVISIBLE);
                    isRunning = false;
                    if (resultBitmap != null) {
                        Glide.with(this).load(resultBitmap).into(imgAfter);
                        imgAfter.setVisibility(View.VISIBLE);
                        labelAfter.setText("自定义模型效果");
                        labelAfter.setVisibility(View.VISIBLE);
                        Toast.makeText(this, "模型推理完成", Toast.LENGTH_SHORT).show();
                    } else {
                        Toast.makeText(this, "模型推理失败", Toast.LENGTH_SHORT).show();
                    }
                });
            }).start();
            return;
        }

        // Default HMS segmentation mode
        isRunning = true;
        progressBar.setVisibility(View.VISIBLE);

        MLFrame frame = new MLFrame.Creator().setBitmap(originBitmap).create();
        Task<MLImageSegmentation> task = analyzer.asyncAnalyseFrame(frame);
        task.addOnSuccessListener(segmentation -> {
            Bitmap foreground = segmentation.getForeground();
            if (foreground != null) {
                resultBitmap = SuperResolutionEngine.blurBackground(originBitmap, foreground, BLUR_RADIUS);
                runOnUiThread(() -> showResult());
            } else {
                runOnUiThread(() -> {
                    progressBar.setVisibility(View.INVISIBLE);
                    isRunning = false;
                    Toast.makeText(this, "未检测到人物", Toast.LENGTH_SHORT).show();
                });
            }
        }).addOnFailureListener(e -> {
            Log.e(TAG, "分割失败", e);
            runOnUiThread(() -> {
                progressBar.setVisibility(View.INVISIBLE);
                isRunning = false;
                Toast.makeText(this, "人像分割失败: " + e.getMessage(), Toast.LENGTH_SHORT).show();
            });
        });
    }

    private void showResult() {
        progressBar.setVisibility(View.INVISIBLE);
        isRunning = false;

        Glide.with(this).load(resultBitmap).into(imgAfter);
        imgAfter.setVisibility(View.VISIBLE);
        labelAfter.setVisibility(View.VISIBLE);
        Toast.makeText(this, "虚化完成", Toast.LENGTH_SHORT).show();
    }

    public void onClickSave(View view) {
        if (resultBitmap == null) {
            Toast.makeText(this, "请先完成背景虚化", Toast.LENGTH_SHORT).show();
            return;
        }
        saveToAlbum(resultBitmap);
        Toast.makeText(this, "已保存到相册", Toast.LENGTH_SHORT).show();
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, @Nullable Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode != RESULT_OK) return;

        if (requestCode == RC_CHOOSE_PHOTO && data != null && data.getData() != null) {
            loadImage(data.getData());
        } else if (requestCode == RC_TAKE_PHOTO && photoUri != null) {
            loadImage(photoUri);
        } else if (requestCode == RC_PICK_MODEL && data != null && data.getData() != null) {
            loadCustomModel(data.getData());
        }
    }

    private void loadCustomModel(Uri uri) {
        File dst = new File(getFilesDir(), "custom_blur.ms");
        try (InputStream in = getContentResolver().openInputStream(uri);
             OutputStream out = new FileOutputStream(dst)) {
            byte[] buf = new byte[8*1024]; int n;
            while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
            boolean ok = srEngine.loadModel(dst.getAbsolutePath());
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
            if (maxDim > 1200) {
                sampleSize = maxDim / 600;
            }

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
            Log.e(TAG, "加载图片失败", e);
            Toast.makeText(this, "加载图片失败", Toast.LENGTH_SHORT).show();
        }
    }

    private void saveToAlbum(Bitmap bitmap) {
        ContentResolver resolver = getContentResolver();
        ContentValues values = new ContentValues();
        values.put(MediaStore.Images.Media.DISPLAY_NAME, "Blur_" + System.currentTimeMillis() + ".jpg");
        values.put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg");
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            values.put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/MindSpore");
            values.put(MediaStore.Images.Media.IS_PENDING, 1);
        }

        Uri uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values);
        if (uri == null) {
            saveToFileFallback(bitmap);
            return;
        }

        try (OutputStream os = resolver.openOutputStream(uri)) {
            if (os != null) {
                bitmap.compress(Bitmap.CompressFormat.JPEG, 95, os);
            }
        } catch (Exception e) {
            Log.e(TAG, "保存失败", e);
            resolver.delete(uri, null, null);
            saveToFileFallback(bitmap);
            return;
        }

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            values.clear();
            values.put(MediaStore.Images.Media.IS_PENDING, 0);
            resolver.update(uri, values, null, null);
        }
    }

    private void saveToFileFallback(Bitmap bitmap) {
        String fileName = "Blur_" + System.currentTimeMillis() + ".jpg";
        File root = new File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES), "MindSpore");
        if (!root.exists()) root.mkdirs();
        File file = new File(root, fileName);
        try (FileOutputStream os = new FileOutputStream(file)) {
            bitmap.compress(Bitmap.CompressFormat.JPEG, 95, os);
        } catch (Exception e) {
            Log.e(TAG, "Fallback save failed", e);
        }
        Intent intent = new Intent(Intent.ACTION_MEDIA_SCANNER_SCAN_FILE);
        intent.setData(Uri.fromFile(file));
        sendBroadcast(intent);
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (analyzer != null) {
            try { analyzer.stop(); } catch (IOException e) { Log.e(TAG, "stop failed", e); }
        }
        srEngine.release();
    }
}
