package com.mindspore.imageobject.imageclassification.ui;

import android.graphics.Bitmap;
import android.graphics.Color;
import android.os.Bundle;
import android.text.TextUtils;
import android.util.Log;
import android.view.Gravity;
import android.view.Menu;
import android.view.MenuItem;
import android.view.View;
import android.view.ViewGroup;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.UiThread;
import androidx.appcompat.app.AppCompatActivity;
import androidx.appcompat.widget.Toolbar;

import com.alibaba.android.arouter.facade.annotation.Route;
import com.alibaba.android.arouter.launcher.ARouter;
import com.mindspore.common.config.MSLinkUtils;
import com.mindspore.common.utils.Utils;
import com.mindspore.customview.dialog.NoticeDialog;
import com.mindspore.imageobject.R;
import com.mindspore.imageobject.camera.CameraPreview;
import com.mindspore.imageobject.imageclassification.bean.RecognitionImageBean;
import com.mindspore.imageobject.imageclassification.help.ImageTrackingMobile;

@Route(path = "/imageobject/ImageCameraActivity")
public class ImageCameraActivity extends AppCompatActivity implements CameraPreview.RecognitionDataCallBack {
    private static final String TAG = "ImageCameraActivity";

    private static final String MODEL_QUANT = "model/mobilenetv2_quant.ms";
    private static final String MODEL_ORIG = "model/mobilenetv2.ms";
    private boolean useQuantModel = true;
    private LinearLayout bottomLayout;
    private CameraPreview cameraPreview;
    private ImageTrackingMobile imageTrackingMobile;
    private RecognitionImageBean bean;
    private NoticeDialog noticeDialog;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        ARouter.getInstance().inject(this);
        setContentView(R.layout.activity_image_camera);
        cameraPreview = findViewById(R.id.image_camera_preview);
        bottomLayout = findViewById(R.id.layout_bottom_content);
        cameraPreview.setVisibility(View.VISIBLE);
        init();
    }

    private void init() {
        Toolbar mToolbar = findViewById(R.id.image_camera_toolbar);
        mToolbar.setTitle(getString(R.string.image_camera_title));
        loadCurrentModel();
        cameraPreview.addImageRecognitionDataCallBack(this);
        setSupportActionBar(mToolbar);
        mToolbar.setNavigationOnClickListener(view -> finish());
        addModelLabel();
    }

    private void loadCurrentModel() {
        String path = useQuantModel ? MODEL_QUANT : MODEL_ORIG;
        imageTrackingMobile = new ImageTrackingMobile(this);
        boolean ret = imageTrackingMobile.loadModelFromBuf(path);
        Log.d(TAG, "Loading " + path + " return: " + ret);
    }

    private void addModelLabel() {
        TextView label = new TextView(this);
        label.setLayoutParams(new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        label.setText(useQuantModel ? "INT8量化模型 (11.2MB) - 点击切换" : "FP32原始模型 (13.7MB) - 点击切换");
        label.setTextColor(Color.parseColor("#4CAF50"));
        label.setTextSize(11);
        label.setPadding(8, 6, 8, 6);
        label.setOnClickListener(v -> {
            imageTrackingMobile.unloadModel();
            useQuantModel = !useQuantModel;
            loadCurrentModel();
            Toast.makeText(this, "已切换: " + (useQuantModel ? "量化模型" : "原始模型"), Toast.LENGTH_SHORT).show();
        });
        bottomLayout.addView(label);
    }

    @Override
    public boolean onCreateOptionsMenu(Menu menu) {
        getMenuInflater().inflate(R.menu.menu_setting_app, menu);
        return true;
    }

    @Override
    public boolean onOptionsItemSelected(MenuItem item) {
        if (item.getItemId() == R.id.item_help) showHelpDialog();
        else if (item.getItemId() == R.id.item_more) Utils.openBrowser(this, MSLinkUtils.HELP_IMAGE_CLASSIFICATION);
        return super.onOptionsItemSelected(item);
    }

    private void showHelpDialog() {
        noticeDialog = new NoticeDialog(this);
        noticeDialog.setTitleString(getString(R.string.explain_title));
        noticeDialog.setContentString(getString(R.string.explain_image_classification));
        noticeDialog.setYesOnclickListener(() -> noticeDialog.dismiss());
        noticeDialog.show();
    }

    @Override protected void onResume() { super.onResume(); cameraPreview.onResume(this); }
    @Override protected void onPause() { super.onPause(); cameraPreview.onPause(); }

    @Override
    protected void onStop() {
        super.onStop();
        if (imageTrackingMobile != null) {
            imageTrackingMobile.unloadModel();
            Log.d(TAG, "Unload model: " + true);
        }
    }

    @Override
    public void onRecognitionBitmapCallBack(Bitmap bitmap) {
        long startTime = System.currentTimeMillis();
        String result = imageTrackingMobile.MindSpore_runnet(bitmap);
        long endTime = System.currentTimeMillis();
        onRecognitionDataCallBack(result, (endTime - startTime) + "ms ");
        if (!bitmap.isRecycled()) bitmap.recycle();
    }

    public void onRecognitionDataCallBack(final String result, final String time) {
        if (TextUtils.isEmpty(result)) return;
        int maxIndex = Integer.parseInt(result);
        String[] IMAGECONTENT = getResources().getStringArray(R.array.image_category_old);
        runOnUiThread(() -> showResultsInImage(IMAGECONTENT[maxIndex], time));
    }

    @UiThread
    protected void showResultsInImage(String result, String time) {
        // 保留模型标签，只替换结果内容
        bottomLayout.removeAllViews();
        if (!TextUtils.isEmpty(result)) {
            HorTextView horTextView = new HorTextView(this);
            horTextView.setLeftTitle(result);
            horTextView.setBottomLineVisible(View.VISIBLE);
            bottomLayout.addView(horTextView);
        } else {
            showLoadView();
        }
        // 重新添加模型标签在底部
        addModelLabel();
    }

    private void showLoadView() {
        TextView textView = new TextView(this);
        textView.setLayoutParams(new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        textView.setText(getResources().getString(R.string.title_keep));
        textView.setGravity(Gravity.CENTER);
        textView.setTextColor(Color.BLACK);
        textView.setTextSize(30);
        bottomLayout.addView(textView);
    }
}
