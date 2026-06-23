package com.mindspore.derain;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Color;
import android.util.Log;

import com.mindspore.lite.LiteSession;
import com.mindspore.lite.MSTensor;
import com.mindspore.lite.Model;
import com.mindspore.lite.config.CpuBindMode;
import com.mindspore.lite.config.DeviceType;
import com.mindspore.lite.config.MSConfig;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import java.util.Map;

/**
 * Dark Channel Prior 去雾 (CVPR 2009)
 * J(x) = (I(x) - A) / max(t(x), t0) + A
 */
public class DerainEngine {

    private static int clamp(int v, int lo, int hi) {
        return Math.max(lo, Math.min(hi, v));
    }
    private static int clamp255(int v) { return clamp(v, 0, 255); }

    public static Bitmap dehaze(Bitmap src) {
        int w = src.getWidth(), h = src.getHeight();
        int[] p = new int[w * h];
        src.getPixels(p, 0, w, 0, 0, w, h);

        // Extract RGB
        float[] r = new float[w*h], g = new float[w*h], b = new float[w*h];
        for (int i = 0; i < w*h; i++) {
            r[i] = (p[i]>>16)&0xFF; g[i] = (p[i]>>8)&0xFF; b[i] = p[i]&0xFF;
        }

        // 1. Dark channel
        int ps = 7; // patch half-size
        float[] dark = new float[w*h];
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                float minVal = 255;
                for (int dy = -ps; dy <= ps; dy++) {
                    for (int dx = -ps; dx <= ps; dx++) {
                        int idx = clamp(y+dy,0,h-1)*w + clamp(x+dx,0,w-1);
                        float v = Math.min(r[idx], Math.min(g[idx], b[idx]));
                        if (v < minVal) minVal = v;
                    }
                }
                dark[y*w+x] = minVal;
            }
        }

        // 2. Atmospheric light A: top 0.1% brightest in dark channel
        float[] darkCopy = dark.clone();
        java.util.Arrays.sort(darkCopy);
        float thresh = darkCopy[Math.max(0, (int)(w*h*0.999))];
        float Ar = 0, Ag = 0, Ab = 0;
        int cnt = 0;
        for (int i = 0; i < w*h; i++) {
            if (dark[i] >= thresh) {
                Ar += r[i]; Ag += g[i]; Ab += b[i]; cnt++;
            }
        }
        if (cnt > 0) { Ar /= cnt; Ag /= cnt; Ab /= cnt; }

        // 3. Transmission: t = 1 - ω * dark(I/A)
        float omega = 0.75f;
        float[] t = new float[w*h];
        float[] skyWeight = new float[w*h]; // 天空区域权重
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                float minVal = 1.0f;
                for (int dy = -ps; dy <= ps; dy++) {
                    for (int dx = -ps; dx <= ps; dx++) {
                        int idx = clamp(y+dy,0,h-1)*w + clamp(x+dx,0,w-1);
                        float v = Math.min(r[idx]/Ar, Math.min(g[idx]/Ag, b[idx]/Ab));
                        if (v < minVal) minVal = v;
                    }
                }
                t[y*w+x] = 1.0f - omega * minVal;

                // Sky detection: |I-A| small → bright/sky region → less dehazing
                int idx = y*w+x;
                float diff = (Math.abs(r[idx]-Ar) + Math.abs(g[idx]-Ag) + Math.abs(b[idx]-Ab)) / (3*255f);
                skyWeight[idx] = Math.min(1.0f, diff / 0.3f); // 0=接近天空, 1=远离天空
            }
        }

        // 4. Guided filter: heavy smoothing to eliminate halos (large radius, large eps)
        t = guidedFilter(t, dark, w, h, 40, 0.01f);

        // 5. Sky-aware recovery: blend between dehazed result and original in sky regions
        float t0 = 0.1f;
        int[] out = new int[w*h];
        for (int i = 0; i < w*h; i++) {
            float tt = Math.max(t[i], t0);
            // Dehazed pixel
            int dr = clamp255((int)((r[i]-Ar)/tt + Ar));
            int dg = clamp255((int)((g[i]-Ag)/tt + Ag));
            int db = clamp255((int)((b[i]-Ab)/tt + Ab));

            // Blend with original in sky regions to prevent artifacts
            float sw = skyWeight[i];
            int rr = clamp255((int)(sw*dr + (1-sw)*r[i]));
            int gg = clamp255((int)(sw*dg + (1-sw)*g[i]));
            int bb = clamp255((int)(sw*db + (1-sw)*b[i]));
            out[i] = Color.rgb(rr, gg, bb);
        }

        Bitmap res = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
        res.setPixels(out, 0, w, 0, 0, w, h);
        return res;
    }

    // Simplified guided filter using box filter
    private static float[] guidedFilter(float[] p, float[] I, int w, int h, int r, float eps) {
        int n = w * h;
        int kSize = (2*r+1)*(2*r+1);

        // mean_I, mean_p, mean_Ip, mean_II via box filter
        float[] meanI = boxFilter(I, w, h, r);
        float[] meanP = boxFilter(p, w, h, r);

        float[] Ip = new float[n];
        float[] II = new float[n];
        for (int i = 0; i < n; i++) { Ip[i] = I[i]*p[i]; II[i] = I[i]*I[i]; }
        float[] meanIp = boxFilter(Ip, w, h, r);
        float[] meanII = boxFilter(II, w, h, r);

        // cov_Ip = mean_Ip - mean_I * mean_p
        // var_I = mean_II - mean_I * mean_I
        float[] a = new float[n], b_arr = new float[n];
        for (int i = 0; i < n; i++) {
            float cov = meanIp[i] - meanI[i]*meanP[i];
            float var = meanII[i] - meanI[i]*meanI[i] + eps;
            a[i] = cov / var;
            b_arr[i] = meanP[i] - a[i]*meanI[i];
        }

        float[] meanA = boxFilter(a, w, h, r);
        float[] meanB = boxFilter(b_arr, w, h, r);

        float[] q = new float[n];
        for (int i = 0; i < n; i++) {
            q[i] = meanA[i]*I[i] + meanB[i];
            if (q[i] < 0.05f) q[i] = 0.05f; else if (q[i] > 0.95f) q[i] = 0.95f;
        }
        return q;
    }

    private static float[] boxFilter(float[] src, int w, int h, int r) {
        float[] tmp = boxFilter1D(src, w, h, r, true);
        return boxFilter1D(tmp, w, h, r, false);
    }

    private static float[] boxFilter1D(float[] src, int w, int h, int r, boolean horiz) {
        float[] dst = new float[w*h];
        int len = horiz ? w : h;
        int stride = horiz ? 1 : w;
        int lines = horiz ? h : w;
        for (int line = 0; line < lines; line++) {
            int base = horiz ? line*w : line;
            double sum = 0;
            int cnt = 0;
            for (int i = 0; i < len + r; i++) {
                if (i < len) { sum += src[base + i*stride]; cnt++; }
                if (i >= 2*r+1) { sum -= src[base + (i-2*r-1)*stride]; cnt--; }
                if (i >= r) dst[base + (i-r)*stride] = (float)(sum/cnt);
            }
        }
        return dst;
    }

    // ---- Custom .ms model support ----
    private Context ctx;
    private LiteSession session;
    private Model model;
    private boolean modelReady = false;

    public DerainEngine(Context ctx) { this.ctx = ctx; }

    public boolean loadModel(String path) {
        freeModel();
        model = new Model();
        if (!model.loadModel(path)) { Log.e("DerainEngine","loadModel failed"); return false; }
        MSConfig cfg = new MSConfig();
        cfg.init(DeviceType.DT_CPU, 2, CpuBindMode.MID_CPU);
        session = new LiteSession();
        if (!session.init(cfg)) { cfg.free(); model.free(); return false; }
        cfg.free();
        if (!session.compileGraph(model)) { model.freeBuffer(); return false; }
        model.freeBuffer();
        modelReady = true;
        Log.i("DerainEngine", "Custom model loaded: " + path);
        return true;
    }

    public boolean isModelReady() { return modelReady; }

    public Bitmap runModel(Bitmap input) {
        if (!modelReady) return null;
        int w = input.getWidth(), h = input.getHeight();
        ByteBuffer buf = ByteBuffer.allocateDirect(w*h*3*4);
        buf.order(ByteOrder.nativeOrder());
        int[] px = new int[w*h];
        input.getPixels(px,0,w,0,0,w,h);
        for (int p : px) {
            buf.putFloat(((p>>16)&0xFF)/255f);
            buf.putFloat(((p>>8)&0xFF)/255f);
            buf.putFloat((p&0xFF)/255f);
        }
        buf.rewind();
        List<MSTensor> ins = session.getInputs();
        if (ins.isEmpty()) return null;
        ins.get(0).setData(buf);
        if (!session.runGraph()) return null;
        Map<String,MSTensor> outs = session.getOutputMapByTensor();
        float[] data = null;
        for (String n : session.getOutputTensorNames()) {
            MSTensor t = outs.get(n);
            if (t!=null) { data = t.getFloatData(); break; }
        }
        if (data == null) return null;
        Bitmap out = Bitmap.createBitmap(w,h,Bitmap.Config.ARGB_8888);
        int plane = w*h;
        for (int y=0; y<h; y++) {
            for (int x=0; x<w; x++) {
                int i = y*w+x;
                int r = Math.max(0,Math.min(255,(int)(data[i]*255)));
                int g = Math.max(0,Math.min(255,(int)(data[i+plane]*255)));
                int b = Math.max(0,Math.min(255,(int)(data[i+2*plane]*255)));
                out.setPixel(x,y,Color.rgb(r,g,b));
            }
        }
        return out;
    }

    private void freeModel() {
        if (session != null) { session.free(); session = null; }
        if (model != null) { model.free(); model = null; }
        modelReady = false;
    }

    public void release() { freeModel(); }
}
