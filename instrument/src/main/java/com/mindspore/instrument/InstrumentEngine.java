package com.mindspore.instrument;

import android.content.Context;
import android.media.MediaCodec;
import android.media.MediaExtractor;
import android.media.MediaFormat;
import android.net.Uri;
import android.util.Log;

import com.mindspore.lite.LiteSession;
import com.mindspore.lite.MSTensor;
import com.mindspore.lite.Model;
import com.mindspore.lite.config.CpuBindMode;
import com.mindspore.lite.config.DeviceType;
import com.mindspore.lite.config.MSConfig;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.ShortBuffer;
import java.util.List;
import java.util.Map;

public class InstrumentEngine {

    private static final String TAG = "InstrumentEngine";
    private static final int TARGET_SAMPLE_RATE = 16000;
    private static final int EXTRACT_SECS = 2;
    private static final int N_MELS = 64;
    private static final int N_FFT = 512;
    private static final int HOP_LEN = 128;

    public static final String[] INSTRUMENTS = {
        "钢琴", "吉他", "小提琴", "鼓", "萨克斯", "长笛", "大提琴", "小号"
    };

    private Context ctx;

    public InstrumentEngine(Context ctx) {
        this.ctx = ctx;
        loadDefaultModel();
    }

    private void loadDefaultModel() {
        try {
            model = new Model();
            if (model.loadModel(ctx, "instrument.ms")) {
                MSConfig cfg = new MSConfig();
                cfg.init(DeviceType.DT_CPU, 2, CpuBindMode.MID_CPU);
                session = new LiteSession();
                if (session.init(cfg)) {
                    cfg.free();
                    if (session.compileGraph(model)) {
                        model.freeBuffer();
                        modelReady = true;
                        Log.i(TAG, "Default model loaded from assets");
                        return;
                    }
                }
                cfg.free();
                model.free();
            }
            Log.w(TAG, "Default model not found, using heuristic");
        } catch (Exception e) {
            Log.w(TAG, "Model load failed: " + e.getMessage());
        }
    }

    /**
     * 从音频文件中提取 PCM 并做特征分析
     * @param startSec 起始时间(秒), -1 表示从中间截取
     */
    public AudioFeatures extractFromFile(Uri uri, float startSec) {
        try {
            short[] pcm = decodeAudio(uri, startSec);
            if (pcm == null || pcm.length < 1000) {
                Log.e(TAG, "Decode failed or too short");
                return null;
            }
            return extractFeatures(pcm);
        } catch (Exception e) {
            Log.e(TAG, "Extract failed", e);
            return null;
        }
    }

    /** 获取音频文件总时长(秒) */
    public float getDuration(Uri uri) {
        try {
            android.media.MediaMetadataRetriever mmr = new android.media.MediaMetadataRetriever();
            mmr.setDataSource(ctx, uri);
            String dur = mmr.extractMetadata(android.media.MediaMetadataRetriever.METADATA_KEY_DURATION);
            mmr.release();
            return dur != null ? Float.parseFloat(dur) / 1000f : 0f;
        } catch (Exception e) {
            return 0f;
        }
    }

    /** MediaExtractor + MediaCodec 解码音频到 PCM */
    private short[] decodeAudio(Uri uri, float startSec) throws IOException {
        MediaExtractor extractor = new MediaExtractor();
        extractor.setDataSource(ctx, uri, null);
        int trackIdx = -1;
        MediaFormat format = null;
        for (int i = 0; i < extractor.getTrackCount(); i++) {
            MediaFormat f = extractor.getTrackFormat(i);
            String mime = f.getString(MediaFormat.KEY_MIME);
            if (mime != null && mime.startsWith("audio/")) {
                trackIdx = i; format = f; break;
            }
        }
        if (trackIdx < 0 || format == null) { extractor.release(); return null; }
        extractor.selectTrack(trackIdx);
        MediaCodec decoder = MediaCodec.createDecoderByType(format.getString(MediaFormat.KEY_MIME));
        decoder.configure(format, null, null, 0);
        decoder.start();

        // 用户指定的起始时间
        long durationUs = format.containsKey(MediaFormat.KEY_DURATION)
                ? format.getLong(MediaFormat.KEY_DURATION) : 10_000_000L;
        long startUs;
        if (startSec >= 0) {
            startUs = (long)(startSec * 1_000_000L);
        } else {
            startUs = Math.max(0, (durationUs - EXTRACT_SECS * 1_000_000L) / 2);
        }
        startUs = Math.min(startUs, Math.max(0, durationUs - EXTRACT_SECS * 1_000_000L));
        extractor.seekTo(startUs, MediaExtractor.SEEK_TO_CLOSEST_SYNC);

        int sampleRate = format.containsKey(MediaFormat.KEY_SAMPLE_RATE)
                ? format.getInteger(MediaFormat.KEY_SAMPLE_RATE) : TARGET_SAMPLE_RATE;

        java.util.ArrayList<Short> allSamples = new java.util.ArrayList<>();
        int maxSamples = sampleRate * EXTRACT_SECS;
        boolean done = false;
        MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();

        while (!done && allSamples.size() < maxSamples) {
            int inIdx = decoder.dequeueInputBuffer(10000);
            if (inIdx >= 0) {
                ByteBuffer inBuf = decoder.getInputBuffer(inIdx);
                int size = extractor.readSampleData(inBuf, 0);
                if (size < 0) {
                    decoder.queueInputBuffer(inIdx, 0, 0, 0,
                            MediaCodec.BUFFER_FLAG_END_OF_STREAM);
                    done = true;
                } else {
                    decoder.queueInputBuffer(inIdx, 0, size,
                            extractor.getSampleTime(), 0);
                    extractor.advance();
                }
            }

            int outIdx = decoder.dequeueOutputBuffer(info, 10000);
            while (outIdx >= 0) {
                if (info.size > 0) {
                    ByteBuffer outBuf = decoder.getOutputBuffer(outIdx);
                    ShortBuffer sb = outBuf.asShortBuffer();
                    int samples = info.size / 2;
                    for (int i = 0; i < samples && allSamples.size() < maxSamples; i++) {
                        allSamples.add(sb.get());
                    }
                }
                decoder.releaseOutputBuffer(outIdx, false);
                outIdx = decoder.dequeueOutputBuffer(info, 0);
            }
        }

        decoder.stop();
        decoder.release();
        extractor.release();

        short[] result = new short[allSamples.size()];
        for (int i = 0; i < result.length; i++) result[i] = allSamples.get(i);
        return result;
    }

    /** 特征提取 */
    public AudioFeatures extractFeatures(short[] samples) {
        double rms = 0;
        for (short s : samples) rms += (double) s * s;
        rms = Math.sqrt(rms / samples.length);

        float[] melFeatures = computeMelSpectrogram(samples);
        float pitch = estimatePitch(samples);
        float zcr = computeZeroCrossingRate(samples);

        return new AudioFeatures(melFeatures, pitch, zcr, rms, samples);
    }

    // ----- 特征提取算法 (同前) -----
    private float[] computeMelSpectrogram(short[] samples) {
        int n = samples.length;
        float[] window = new float[N_FFT];
        for (int i = 0; i < N_FFT; i++) {
            window[i] = 0.54f - 0.46f * (float) Math.cos(2 * Math.PI * i / (N_FFT - 1));
        }
        int nFrames = (n - N_FFT) / HOP_LEN + 1;
        float[] features = new float[N_MELS];
        for (int frame = 0; frame < nFrames; frame++) {
            int offset = frame * HOP_LEN;
            if (offset + N_FFT > n) break;
            float[] real = new float[N_FFT], imag = new float[N_FFT];
            for (int i = 0; i < N_FFT; i++) real[i] = samples[offset + i] * window[i];
            fft(real, imag);
            float[] power = new float[N_FFT / 2];
            for (int i = 0; i < N_FFT / 2; i++) {
                power[i] = (real[i] * real[i] + imag[i] * imag[i]) / (N_FFT * N_FFT);
            }
            for (int b = 0; b < N_MELS; b++) {
                float ml = melToHz(b * hzToMel(TARGET_SAMPLE_RATE / 2f) / N_MELS);
                float mh = melToHz((b + 1) * hzToMel(TARGET_SAMPLE_RATE / 2f) / N_MELS);
                int bl = Math.max(0, (int) (ml * N_FFT / TARGET_SAMPLE_RATE));
                int bh = Math.min(N_FFT / 2 - 1, (int) (mh * N_FFT / TARGET_SAMPLE_RATE));
                float sum = 0;
                for (int i = bl; i <= bh; i++) sum += power[i];
                features[b] += sum;
            }
        }
        for (int b = 0; b < N_MELS; b++) features[b] /= Math.max(1, nFrames);
        return features;
    }

    private void fft(float[] real, float[] imag) {
        int n = real.length;
        for (int i = 1, j = 0; i < n; i++) {
            int bit = n >> 1;
            for (; (j & bit) != 0; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) {
                float tr = real[i]; real[i] = real[j]; real[j] = tr;
                float ti = imag[i]; imag[i] = imag[j]; imag[j] = ti;
            }
        }
        for (int len = 2; len <= n; len <<= 1) {
            double ang = -2 * Math.PI / len;
            float wr = (float) Math.cos(ang), wi = (float) Math.sin(ang);
            for (int i = 0; i < n; i += len) {
                float cr = 1, ci = 0;
                for (int j = 0; j < len / 2; j++) {
                    int a = i + j, b = i + j + len / 2;
                    float tr = cr * real[b] - ci * imag[b];
                    float ti = cr * imag[b] + ci * real[b];
                    real[b] = real[a] - tr; imag[b] = imag[a] - ti;
                    real[a] += tr; imag[a] += ti;
                    float nr = cr * wr - ci * wi;
                    ci = ci * wr + cr * wi;
                    cr = nr;
                }
            }
        }
    }

    private float hzToMel(float hz) { return 2595f * (float) Math.log10(1 + hz / 700f); }
    private float melToHz(float mel) { return 700f * (float) (Math.pow(10, mel / 2595f) - 1); }

    private float estimatePitch(short[] samples) {
        int n = Math.min(samples.length, TARGET_SAMPLE_RATE / 4);
        float maxVal = -1; int maxLag = 16;
        for (int lag = 16; lag < n / 2; lag++) {
            double sum = 0;
            for (int i = 0; i < n - lag; i++) sum += (double) samples[i] * samples[i + lag];
            if (sum > maxVal) { maxVal = (float) sum; maxLag = lag; }
        }
        if (maxVal < 100) return -1;
        return (float) TARGET_SAMPLE_RATE / maxLag;
    }

    private float computeZeroCrossingRate(short[] samples) {
        int c = 0;
        for (int i = 1; i < samples.length; i++) {
            if ((samples[i] >= 0 && samples[i-1] < 0) || (samples[i] < 0 && samples[i-1] >= 0)) c++;
        }
        return (float) c / samples.length;
    }

    // ---- .ms model support ----
    private LiteSession session;
    private Model model;
    private boolean modelReady = false;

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
        model.freeBuffer(); modelReady = true;
        return true;
    }

    public boolean isModelReady() { return modelReady; }

    public int runModel(float[] melFeatures) {
        if (!modelReady || melFeatures == null) return -1;
        try {
            // Normalize features to [0,1] same as training
            float maxVal = 0.001f;
            for (float f : melFeatures) if (f > maxVal) maxVal = f;
            ByteBuffer buf = ByteBuffer.allocateDirect(melFeatures.length * 4);
            buf.order(ByteOrder.nativeOrder());
            for (float f : melFeatures) buf.putFloat(f / maxVal);
            buf.rewind();

            List<MSTensor> ins = session.getInputs();
            if (ins.isEmpty()) return -1;
            ins.get(0).setData(buf);
            if (!session.runGraph()) return -1;
            Map<String,MSTensor> outs = session.getOutputMapByTensor();
            float[] data = null;
            for (String n : session.getOutputTensorNames()) {
                MSTensor t = outs.get(n); if (t!=null) { data = t.getFloatData(); break; }
            }
            if (data == null) return -1;
            int maxIdx = 0;
            for (int i = 1; i < data.length; i++) if (data[i] > data[maxIdx]) maxIdx = i;
            return maxIdx;
        } catch (Exception e) {
            Log.e(TAG, "Model inference failed", e);
            return -1;
        }
    }

    private void freeModel() {
        if (session != null) { session.free(); session = null; }
        if (model != null) { model.free(); model = null; }
        modelReady = false;
    }
    public void release() { freeModel(); }

    public static class AudioFeatures {
        public final float[] melFeatures;
        public final float pitchHz, zeroCrossRate;
        public final double rms;
        public final short[] rawSamples;

        AudioFeatures(float[] mf, float p, float zcr, double r, short[] raw) {
            melFeatures = mf; pitchHz = p; zeroCrossRate = zcr;
            rms = r; rawSamples = raw;
        }
    }
}
