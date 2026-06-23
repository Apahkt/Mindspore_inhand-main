package com.mindspore.superresolution;

import android.graphics.Bitmap;
import android.graphics.Color;

public class BitmapUtils {

    private static int clamp(int v, int lo, int hi) {
        return Math.max(lo, Math.min(hi, v));
    }

    /** Box blur for background blur effect */
    public static Bitmap boxBlurBitmap(Bitmap src, int radius) {
        int w = src.getWidth(), h = src.getHeight(), r = Math.max(1, radius);
        int[] pixels = new int[w * h];
        src.getPixels(pixels, 0, w, 0, 0, w, h);

        int[] tmp = new int[w * h];
        for (int y = 0; y < h; y++) {
            int rowOff = y * w;
            long rs = 0, gs = 0, bs = 0;
            int count = 0;
            for (int x = 0; x < w + r; x++) {
                if (x < w) {
                    int p = pixels[rowOff + x];
                    rs += (p >> 16) & 0xFF; gs += (p >> 8) & 0xFF; bs += p & 0xFF;
                    count++;
                }
                if (x >= 2 * r + 1) {
                    int p = pixels[rowOff + x - 2 * r - 1];
                    rs -= (p >> 16) & 0xFF; gs -= (p >> 8) & 0xFF; bs -= p & 0xFF;
                    count--;
                }
                if (x >= r) {
                    tmp[rowOff + x - r] = Color.rgb(
                            clamp((int)(rs/count),0,255),
                            clamp((int)(gs/count),0,255),
                            clamp((int)(bs/count),0,255));
                }
            }
        }

        int[] out = new int[w * h];
        for (int x = 0; x < w; x++) {
            long rs = 0, gs = 0, bs = 0;
            int count = 0;
            for (int y = 0; y < h + r; y++) {
                if (y < h) {
                    int p = tmp[y * w + x];
                    rs += (p >> 16) & 0xFF; gs += (p >> 8) & 0xFF; bs += p & 0xFF;
                    count++;
                }
                if (y >= 2 * r + 1) {
                    int p = tmp[(y - 2 * r - 1) * w + x];
                    rs -= (p >> 16) & 0xFF; gs -= (p >> 8) & 0xFF; bs -= p & 0xFF;
                    count--;
                }
                if (y >= r) {
                    out[(y - r) * w + x] = Color.rgb(
                            clamp((int)(rs/count),0,255),
                            clamp((int)(gs/count),0,255),
                            clamp((int)(bs/count),0,255));
                }
            }
        }

        Bitmap result = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
        result.setPixels(out, 0, w, 0, 0, w, h);
        return result;
    }

    public static void recycleBitmap(Bitmap... bitmaps) {
        for (Bitmap bitmap : bitmaps) {
            if (bitmap != null && !bitmap.isRecycled()) {
                bitmap.recycle();
            }
        }
    }
}
