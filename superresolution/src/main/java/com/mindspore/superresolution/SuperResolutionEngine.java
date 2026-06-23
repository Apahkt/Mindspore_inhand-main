package com.mindspore.superresolution;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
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

public class SuperResolutionEngine {

    private static final String TAG = "BgBlurEngine";

    public static Bitmap blurBackground(Bitmap original, Bitmap foregroundMask, int blurRadius) {
        int w = original.getWidth(), h = original.getHeight();
        Bitmap result = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
        Canvas canvas = new Canvas(result);
        Bitmap blurred = BitmapUtils.boxBlurBitmap(original, blurRadius);
        canvas.drawBitmap(blurred, 0, 0, null);
        if (blurred != original && blurred != result) blurred.recycle();
        canvas.drawBitmap(foregroundMask, 0, 0, null);
        return result;
    }

    // ---- Custom .ms model support ----
    private Context ctx;
    private LiteSession session;
    private Model model;
    private boolean modelReady = false;
    private String modelPath;

    public SuperResolutionEngine(Context ctx) { this.ctx = ctx; }

    public boolean loadModel(String path) {
        freeModel();
        model = new Model();
        if (!model.loadModel(path)) { Log.e(TAG,"loadModel failed"); return false; }
        MSConfig cfg = new MSConfig();
        cfg.init(DeviceType.DT_CPU, 2, CpuBindMode.MID_CPU);
        session = new LiteSession();
        if (!session.init(cfg)) { cfg.free(); model.free(); return false; }
        cfg.free();
        if (!session.compileGraph(model)) { model.freeBuffer(); return false; }
        model.freeBuffer();
        modelPath = path;
        modelReady = true;
        Log.i(TAG, "Custom model loaded: " + path);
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
        for (int p : px) { buf.putFloat(((p>>16)&0xFF)/255f); buf.putFloat(((p>>8)&0xFF)/255f); buf.putFloat((p&0xFF)/255f); }
        buf.rewind();

        List<MSTensor> ins = session.getInputs();
        if (ins.isEmpty()) return null;
        ins.get(0).setData(buf);

        if (!session.runGraph()) return null;

        Map<String,MSTensor> outs = session.getOutputMapByTensor();
        float[] data = null;
        for (String n : session.getOutputTensorNames()) { MSTensor t = outs.get(n); if (t!=null){ data = t.getFloatData(); break; } }
        if (data == null) return null;

        Bitmap out = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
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
