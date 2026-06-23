package com.mindspore.sentiment;

import android.content.Context;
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

public class SentimentEngine {

    private static final String TAG = "SentimentEngine";
    private static final int FEAT_DIM = 128;
    public static final String[] LABELS = {"负面", "中性", "正面"};

    // 128字符特征词典 (与训练脚本一致)
    private static final String VOCAB =
        "好棒赞优秀喜欢开心满意高兴完美精彩给力值得推荐超值牛逼舒服温暖感动惊喜" +
        "差烂讨厌垃圾恶心失望后悔愤怒难过伤心糟糕坑爹骗坑害麻烦郁闷烦躁痛苦" +
        "的了在是我有这个不他一人中大来上到们说子时为出就也要会可下过天去能对" +
        "一二三四五六七八九十千万亿东西南北左右前后里外上下大小多少长短高低好坏" +
        "真假新旧快慢远近轻重";

    private Context ctx;
    private LiteSession session;
    private Model model;
    private boolean modelReady = false;

    public SentimentEngine(Context ctx) {
        this.ctx = ctx;
        loadDefaultModel();
    }

    private void loadDefaultModel() {
        try {
            model = new Model();
            if (model.loadModel(ctx, "sentiment.ms")) {
                MSConfig cfg = new MSConfig();
                cfg.init(DeviceType.DT_CPU, 2, CpuBindMode.MID_CPU);
                session = new LiteSession();
                if (session.init(cfg)) {
                    cfg.free();
                    if (session.compileGraph(model)) {
                        model.freeBuffer();
                        modelReady = true;
                        Log.i(TAG, "Model loaded");
                        return;
                    }
                }
                cfg.free(); model.free();
            }
        } catch (Exception e) { Log.w(TAG, "No model: " + e.getMessage()); }
    }

    public boolean isModelReady() { return modelReady; }

    /** 文本→特征向量 */
    public float[] extractFeatures(String text) {
        float[] feat = new float[FEAT_DIM];
        int total = 0;
        for (int i = 0; i < text.length(); i++) {
            int idx = VOCAB.indexOf(text.charAt(i));
            if (idx >= 0) { feat[idx] += 1; total++; }
        }
        if (total > 0) {
            for (int i = 0; i < FEAT_DIM; i++) feat[i] /= total;
        }
        return feat;
    }

    /** 模型推理 → 结果索引 */
    public int predict(float[] features) {
        if (!modelReady || features == null) return -1;
        try {
            ByteBuffer buf = ByteBuffer.allocateDirect(FEAT_DIM * 4);
            buf.order(ByteOrder.nativeOrder());
            for (float f : features) buf.putFloat(f);
            buf.rewind();
            List<MSTensor> ins = session.getInputs();
            if (ins.isEmpty()) return -1;
            ins.get(0).setData(buf);
            if (!session.runGraph()) return -1;
            Map<String, MSTensor> outs = session.getOutputMapByTensor();
            float[] data = null;
            for (String n : session.getOutputTensorNames()) {
                MSTensor t = outs.get(n);
                if (t != null) { data = t.getFloatData(); break; }
            }
            if (data == null) return -1;
            int maxIdx = 0;
            for (int i = 1; i < data.length; i++) if (data[i] > data[maxIdx]) maxIdx = i;
            return maxIdx;
        } catch (Exception e) { Log.e(TAG, "Infer failed", e); return -1; }
    }

    // 正负面词库 + 否定前缀
    private static final String[] POS_WORDS = {
        "好","棒","赞","优秀","喜欢","开心","满意","高兴","完美","精彩","给力","值得",
        "推荐","超值","牛逼","舒服","温暖","感动","惊喜","不错","很好","挺好","非常好",
        "太好了","厉害","流弊","666","牛","爱了","绝了","真香","好用","实惠","方便",
        "ok","OK","good","nice","great","happy","love","wonderful","excellent",
        "哈哈","嘿嘿","嘻嘻","😊","👍","😄","😁","😍","🥰","🤩",
    };
    private static final String[] NEG_WORDS = {
        "傻逼","脑残","智障","废物","白痴","弱智","狗屎","畜生","杂种","贱人","婊子",
        "滚","操","妈的","尼玛","去死","死全家","死妈","死爹","全家死",
        "cnm","nmsl","sb","fuck","shit","sucks","damn",
        "垃圾","恶心","烂","差","坑","骗","害","可怕","恐怖","吓人","要命",
        "失望透顶","太差了","差劲","超级差","烂透了","坑人","垃圾货",
        "讨厌","后悔","愤怒","难过","伤心","糟糕","郁闷","烦躁","痛苦","崩溃",
        "绝望","折磨","受不了","受不了了","想死","活不下去了",
        "不行","不好","很差","太差","不推荐","不值得","不值","骗人","忽悠","扯淡",
        "假的","骗局","坑爹","辣鸡",
        "唉","哎","呜呜","哭","烦","累","困","无聊","没意思","😞","😭","😤","😡","🤬",
        "呵呵"
    };
    private static final String[] NEGATION = {"不","没","别","无","非","并不","没有"};
    // "日"后跟这些字才算脏话
    private static final String RI_FOLLOW = "你他她它我咱妈爹娘狗了死";

    /** 启发式分类: 整词匹配 + "日"特殊处理 */
    public int classify(String text) {
        if (text == null || text.isEmpty()) return 1;
        try {
            if (text.length() > 500) text = text.substring(0, 500);
            int pos = 0, neg = 0;
            for (int i = 0; i < text.length(); i++) {
                // "日"特殊处理: 日+你/他/妈/爹/狗 等算脏话, 单独"日"不算
                if (text.charAt(i) == '日' && i + 1 < text.length()
                        && RI_FOLLOW.indexOf(text.charAt(i + 1)) >= 0) {
                    neg += 3; i++; continue;
                }
                for (String w : POS_WORDS) {
                    if (text.regionMatches(i, w, 0, w.length())) {
                        boolean negated = false;
                        for (String nw : NEGATION) {
                            if (i >= nw.length() && text.regionMatches(i - nw.length(), nw, 0, nw.length())) {
                                negated = true; break;
                            }
                        }
                        if (negated) neg++; else pos++;
                        i += w.length() - 1;
                        break;
                    }
                }
                for (String w : NEG_WORDS) {
                    if (text.regionMatches(i, w, 0, w.length())) {
                        neg += 3;
                        i += w.length() - 1;
                        break;
                    }
                }
            }
            if (pos == 0 && neg == 0) return 1;
            if (neg > pos * 2) return 0;
            if (pos > neg * 2) return 2;
            if (neg > pos) return 0;
            if (pos > neg) return 2;
            return 1;
        } catch (Exception e) {
            return 1;
        }
    }

    public boolean loadModel(String path) {
        freeModel();
        model = new Model();
        if (!model.loadModel(path)) return false;
        MSConfig cfg = new MSConfig();
        cfg.init(DeviceType.DT_CPU, 2, CpuBindMode.MID_CPU);
        session = new LiteSession();
        if (!session.init(cfg)) { cfg.free(); model.free(); return false; }
        cfg.free();
        if (!session.compileGraph(model)) { model.freeBuffer(); return false; }
        model.freeBuffer();
        modelReady = true;
        return true;
    }

    private void freeModel() {
        if (session != null) { session.free(); session = null; }
        if (model != null) { model.free(); model = null; }
        modelReady = false;
    }

    public void release() { freeModel(); }
}
