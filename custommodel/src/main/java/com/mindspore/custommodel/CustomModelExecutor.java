package com.mindspore.custommodel;

import android.content.Context;
import android.graphics.Bitmap;
import android.os.SystemClock;
import android.util.Log;

import com.mindspore.lite.LiteSession;
import com.mindspore.lite.MSTensor;
import com.mindspore.lite.Model;
import com.mindspore.lite.config.CpuBindMode;
import com.mindspore.lite.config.DeviceType;
import com.mindspore.lite.config.MSConfig;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class CustomModelExecutor {

    private static final String TAG = "CustomModelExec";
    private static final int INPUT_SIZE = 224;
    private static final int NUM_THREADS = 4;

    private Context mContext;
    private LiteSession session;
    private Model model;
    private MSConfig msConfig;
    private boolean isModelLoaded = false;
    private String modelName = "";

    private long preProcessTime, inferenceTime, postProcessTime, fullExecutionTime;

    public CustomModelExecutor(Context context) {
        mContext = context;
    }

    public boolean loadModel(String modelPath) {
        release();
        try {
            model = new Model();
            boolean ok = modelPath.startsWith("/")
                    ? model.loadModel(modelPath)
                    : model.loadModel(mContext, modelPath);
            if (!ok) { Log.e(TAG, "loadModel failed: " + modelPath); return false; }

            msConfig = new MSConfig();
            if (!msConfig.init(DeviceType.DT_CPU, NUM_THREADS, CpuBindMode.MID_CPU)) {
                Log.e(TAG, "MSConfig init failed"); model.free(); return false;
            }

            session = new LiteSession();
            if (!session.init(msConfig)) {
                Log.e(TAG, "Session init failed"); msConfig.free(); model.free(); return false;
            }
            msConfig.free();

            if (!session.compileGraph(model)) {
                Log.e(TAG, "compileGraph failed"); model.freeBuffer(); return false;
            }
            model.freeBuffer();

            isModelLoaded = true;
            modelName = modelPath.substring(modelPath.lastIndexOf('/') + 1);
            Log.i(TAG, "Model loaded: " + modelName);
            return true;
        } catch (Exception e) {
            Log.e(TAG, "Load error: " + e.getMessage());
            return false;
        }
    }

    public ModelExecutionResult execute(Bitmap inputBitmap) {
        if (!isModelLoaded || session == null) { Log.e(TAG, "Not loaded"); return null; }

        try {
            fullExecutionTime = SystemClock.uptimeMillis();

            // 1. Preprocess
            preProcessTime = SystemClock.uptimeMillis();
            Bitmap resized = Bitmap.createScaledBitmap(inputBitmap, INPUT_SIZE, INPUT_SIZE, true);
            ByteBuffer inputBuf = bitmapToByteBuffer(resized);
            if (resized != inputBitmap) resized.recycle();
            preProcessTime = SystemClock.uptimeMillis() - preProcessTime;

            // 2. Set input
            List<MSTensor> inputs = session.getInputs();
            if (inputs.isEmpty()) { Log.e(TAG, "No inputs"); return null; }
            inputs.get(0).setData(inputBuf);

            // 3. Run inference
            inferenceTime = SystemClock.uptimeMillis();
            if (!session.runGraph()) { Log.e(TAG, "runGraph failed"); return null; }
            inferenceTime = SystemClock.uptimeMillis() - inferenceTime;

            // 4. Get outputs
            postProcessTime = SystemClock.uptimeMillis();
            Map<String, MSTensor> outTensors = session.getOutputMapByTensor();
            List<String> outNames = session.getOutputTensorNames();

            float[] outputData = null;
            Map<String, float[]> allOutputs = new HashMap<>();

            for (String name : outNames) {
                MSTensor t = outTensors.get(name);
                if (t != null) {
                    float[] data = t.getFloatData();
                    if (data != null) {
                        allOutputs.put(name, data);
                        if (outputData == null) outputData = data;
                    }
                }
            }
            postProcessTime = SystemClock.uptimeMillis() - postProcessTime;
            fullExecutionTime = SystemClock.uptimeMillis() - fullExecutionTime;

            Log.i(TAG, "Inference done: " + fullExecutionTime + "ms (pre=" + preProcessTime
                    + " infer=" + inferenceTime + " post=" + postProcessTime + ")");

            ModelExecutionResult result = new ModelExecutionResult();
            result.setOutputData(outputData);
            result.setAllOutputs(allOutputs);
            result.setExecutionTime(fullExecutionTime);
            result.setModelName(modelName);
            return result;

        } catch (Exception e) {
            Log.e(TAG, "Execute error: " + e.getMessage());
            return null;
        }
    }

    private ByteBuffer bitmapToByteBuffer(Bitmap bitmap) {
        int w = bitmap.getWidth(), h = bitmap.getHeight();
        ByteBuffer buf = ByteBuffer.allocateDirect(w * h * 3 * 4);
        buf.order(ByteOrder.nativeOrder());
        int[] pixels = new int[w * h];
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h);
        for (int p : pixels) {
            buf.putFloat(((p >> 16) & 0xFF) / 255.0f);
            buf.putFloat(((p >> 8) & 0xFF) / 255.0f);
            buf.putFloat((p & 0xFF) / 255.0f);
        }
        buf.rewind();
        return buf;
    }

    public boolean isModelLoaded() { return isModelLoaded && session != null; }
    public String getModelName() { return modelName; }

    public void release() {
        if (session != null) { session.free(); session = null; }
        if (model != null) { model.free(); model = null; }
        isModelLoaded = false;
    }

    public static class ModelExecutionResult {
        private float[] outputData;
        private Map<String, float[]> allOutputs;
        private long executionTime;
        private String modelName;

        public float[] getOutputData() { return outputData; }
        public void setOutputData(float[] d) { outputData = d; }
        public Map<String, float[]> getAllOutputs() { return allOutputs; }
        public void setAllOutputs(Map<String, float[]> o) { allOutputs = o; }
        public long getExecutionTime() { return executionTime; }
        public void setExecutionTime(long t) { executionTime = t; }
        public String getModelName() { return modelName; }
        public void setModelName(String n) { modelName = n; }
    }
}
