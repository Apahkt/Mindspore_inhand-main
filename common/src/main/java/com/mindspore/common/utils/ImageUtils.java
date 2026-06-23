package com.mindspore.common.utils;

import android.content.ContentResolver;
import android.content.ContentValues;
import android.content.Context;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.media.MediaScannerConnection;
import android.net.Uri;
import android.os.Build;
import android.os.Environment;
import android.provider.MediaStore;
import android.text.TextUtils;
import android.util.Log;
import android.view.View;

import androidx.core.content.FileProvider;

import java.io.File;
import java.io.FileNotFoundException;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;

public class ImageUtils {

    private static final String TAG = "BitmapUtils";

    private static Bitmap loadBitmapFromView(View v, boolean isNeedCrop) {
        int w = v.getWidth();
        int h = v.getHeight();

        Bitmap bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
        Canvas c = new Canvas(bmp);
        v.layout((int) v.getX(), (int) v.getY(),
                (int) v.getX() + w, (int) v.getY() + h);
        v.draw(c);
        return isNeedCrop ? Bitmap.createBitmap(bmp, 0, 0, w / 10 * 9, h / 10 * 9, null, false) : bmp;
    }

    private static Uri sharePic(Context context, Bitmap cachebmp, String child) {
        final File qrImage = new File(context.getExternalCacheDir(), child + ".jpg");
        if (qrImage.exists()) {
            qrImage.delete();
        }
        try {
            qrImage.createNewFile();
        } catch (IOException e) {
            e.printStackTrace();
        }
        FileOutputStream fOut = null;
        try {
            fOut = new FileOutputStream(qrImage);
        } catch (FileNotFoundException e) {
            e.printStackTrace();
        }
        if (cachebmp == null) {
            return null;
        }
        cachebmp.compress(Bitmap.CompressFormat.JPEG, 100, fOut);
        try {
            fOut.flush();
            fOut.close();
        } catch (IOException e) {
            e.printStackTrace();
        }
        Uri photoUri = FileProvider.getUriForFile(
                context, context.getPackageName() + ".fileprovider", qrImage);
        return photoUri;
    }

    public static Uri saveToAlbum(Context context, View view, String child, boolean isNeedCrop) {
        Bitmap cachebmp = loadBitmapFromView(view, isNeedCrop);
        String fileName = TextUtils.isEmpty(child) ? System.currentTimeMillis() + ".jpg" : child + ".jpg";

        ContentResolver resolver = context.getContentResolver();
        ContentValues values = new ContentValues();
        values.put(MediaStore.Images.Media.DISPLAY_NAME, fileName);
        values.put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg");
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            values.put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/MindSpore");
            values.put(MediaStore.Images.Media.IS_PENDING, 1);
        }

        Uri uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values);
        if (uri == null) {
            return saveToAlbumFallback(context, cachebmp, fileName);
        }

        try (OutputStream os = resolver.openOutputStream(uri)) {
            if (os != null) {
                cachebmp.compress(Bitmap.CompressFormat.JPEG, 100, os);
            }
        } catch (IOException e) {
            Log.e(TAG, "MediaStore save failed", e);
            resolver.delete(uri, null, null);
            return saveToAlbumFallback(context, cachebmp, fileName);
        }

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            values.clear();
            values.put(MediaStore.Images.Media.IS_PENDING, 0);
            resolver.update(uri, values, null, null);
        }

        return uri;
    }

    private static Uri saveToAlbumFallback(Context context, Bitmap bitmap, String fileName) {
        File root = new File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES), "MindSpore");
        if (!root.exists()) root.mkdirs();
        File file = new File(root, fileName);
        try (FileOutputStream os = new FileOutputStream(file)) {
            bitmap.compress(Bitmap.CompressFormat.JPEG, 100, os);
        } catch (IOException e) {
            Log.e(TAG, e.getMessage());
            return null;
        }
        MediaScannerConnection.scanFile(context, new String[]{file.getAbsolutePath()}, null, null);
        return FileProvider.getUriForFile(context, context.getPackageName() + ".fileprovider", file);
    }
}
