package local.s10.g12mic;

import android.Manifest;
import android.app.Activity;
import android.content.pm.PackageManager;
import android.graphics.Typeface;
import android.media.AudioDeviceInfo;
import android.media.AudioFormat;
import android.media.AudioManager;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.os.Bundle;
import android.view.WindowManager;
import android.util.Base64;
import android.widget.LinearLayout;
import android.widget.TextView;

import java.io.ByteArrayOutputStream;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.URL;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.security.KeyStore;
import java.security.cert.Certificate;
import java.security.cert.CertificateFactory;
import javax.net.ssl.HttpsURLConnection;
import javax.net.ssl.SSLContext;
import javax.net.ssl.SSLSocketFactory;
import javax.net.ssl.TrustManagerFactory;
import org.json.JSONObject;

// G12 手柄上的录音界面，负责录音并将音频发送到导航主机识别。
public final class RecorderActivity extends Activity {
    private static final int RATE = 16000;
    private static final int SECONDS = 4;
    private static final int MIC_PERMISSION = 8;
    private static final String SERVER = "https://10.21.33.106:18766";
    private static final String DEVICE_KEY = "__G12_DEVICE_KEY__";
    private static final String SERVER_CERTIFICATE = "MIIDIDCCAgigAwIBAgIULf4mVXL7hXBkagNnQ/WLXsAo4M0wDQYJKoZIhvcNAQELBQAwFzEVMBMGA1UEAwwMMTAuMjEuMzMuMTA2MB4XDTI2MTIwMjA4MTY1OVoXDTMxMTIwMTA4MTY1OVowFzEVMBMGA1UEAwwMMTAuMjEuMzMuMTA2MIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEA1NcSgzYcXjYXI9FWylvrSRT6qejPn+CgD7hhdsKREmQMZUsorwJFCHp+xpxABRBf9jYfjvN2VPLip44yQiJcv4e5WjgLpIk9/nI0wn0rL0jvLYJXcDKIwZx4KWiiPt3wzibWIdkYxoND6ya1+OntliYOKwjJ/3AzdVkNmAQfV2b4VXHzjHcUAzR+KZ5xZLCnRnksYYT0634obB4Jfmmb8CdK/8f7sDSaAPGfjZLlLsgxeRfqACRJY+bE5vsgYMj27bRUPs++zEsM/6M32IwlOn8NFe0YVQPlKZK8BASioEAJfOldUQB29wPfslcBPtTucJVxdMMQLMZwEhzK+sWyqwIDAQABo2QwYjAdBgNVHQ4EFgQUdkCcG9dBwmBPcYiIBw3nfNtcJIcwHwYDVR0jBBgwFoAUdkCcG9dBwmBPcYiIBw3nfNtcJIcwDwYDVR0TAQH/BAUwAwEB/zAPBgNVHREECDAGhwQKFSFqMA0GCSqGSIb3DQEBCwUAA4IBAQBX/yBN/qG2Am8+fhOTTaITDTZO9o5z8WUtJY2jgojI4MVOD2LnSt+zwHCd/jZ/EEM6ivSl1C8Anql5Ls7jK58CXjZDvICu0yDXcazqx9DI6r9ujrRAMZoDHQwWTKcJiSWX/bP5bJglyiKWFcOos7mBoc9yD9kfs+3KTyKU4CEe3zXYtpMIpNwHTrqn5He0psJGUERiuc3n3RGYsXNfjNSueeI1adg+CHpRbAPtjnU8CtJ+WEe5EE0TF6a5KuyyaUY4CUMXIm4G8khJgMR97v9haPOgxN8N8P+DLkSzU+b+CwhPWtEES/x/tFgWX/a2qY4BPWz4YQ9STW2rW5GveT3U";
    private TextView status;
    private volatile int generation;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        int padding = Math.round(24 * getResources().getDisplayMetrics().density);
        LinearLayout layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.VERTICAL);
        layout.setPadding(padding, padding, padding, padding);
        TextView heading = new TextView(this);
        heading.setText("G12 巡检录音");
        heading.setTypeface(null, Typeface.BOLD);
        heading.setTextSize(25);
        layout.addView(heading);
        status = new TextView(this);
        status.setTextSize(18);
        status.setPadding(0, padding, 0, padding);
        status.setText("等待机器狗进入 G12 A 键待命。");
        layout.addView(status);
        setContentView(layout);
    }

    @Override protected void onStart() {
        super.onStart();
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, MIC_PERMISSION);
            return;
        }
        startPolling();
    }

    @Override public void onRequestPermissionsResult(int request, String[] permissions, int[] results) {
        super.onRequestPermissionsResult(request, permissions, results);
        if (request == MIC_PERMISSION && results.length > 0 && results[0] == PackageManager.PERMISSION_GRANTED) {
            startPolling();
        }
    }

    // 在后台等待导航主机开放录音窗口，避免阻塞界面。
    private void startPolling() {
        final int session = ++generation;
        new Thread(() -> listen(session), "g12-patrol-listen").start();
    }

    // 按 A 键后录音、上传，并在界面显示整句识别结果。
    private void listen(int session) {
        String lastRecord = "";
        boolean ready = false;
        try {
            SSLSocketFactory tls = trustedServer();
            while (session == generation) {
                try {
                    JSONObject state = request(tls, "/ready", null, null);
                    if (!ready) {
                        show(session, "已连接，按实体 A 键开始录音。");
                        ready = true;
                    }
                    String record = state.optString("record", "");
                    if (record.matches("[0-9a-f]{32}") && !record.equals(lastRecord)) {
                        lastRecord = record;
                        byte[] audio = capture(session);
                        if (session != generation) {
                            return;
                        }
                        show(session, "录音结束，正在转写…");
                        JSONObject reply = request(tls, "/audio", audio, record);
                        boolean matched = reply.optBoolean("matched");
                        boolean test = reply.optBoolean("test_mode");
                        String result = matched ? "整句匹配启动口令" : "未匹配，按 A 可重录";
                        show(session, "转写：" + reply.optString("transcript", "（空）") + "\n"
                                + result + (test ? "\n本次仅测试，机器狗不会移动。" : ""));
                        if (matched && !test) {
                            return;
                        }
                    }
                } catch (Exception error) {
                    show(session, "等待或录音失败：" + error.getMessage());
                    ready = false;
                }
                Thread.sleep(700);
            }
        } catch (Exception error) {
            show(session, "无法启动监听：" + error.getMessage());
        }
    }

    // 在界面线程显示当前会话的提示信息。
    private void show(int session, String text) {
        runOnUiThread(() -> {
            if (session == generation) {
                status.setText(text);
            }
        });
    }

    @Override protected void onStop() {
        ++generation;
        super.onStop();
    }

    // 使用手柄内置麦克风录制 4 秒，并打包为 WAV 音频。
    private byte[] capture(int session) throws IOException {
        int channel = AudioFormat.CHANNEL_IN_MONO;
        int coding = AudioFormat.ENCODING_PCM_16BIT;
        int minimum = AudioRecord.getMinBufferSize(RATE, channel, coding);
        if (minimum <= 0) {
            throw new IOException("手柄不支持 16 kHz 麦克风输入。");
        }
        AudioManager manager = getSystemService(AudioManager.class);
        AudioDeviceInfo builtin = null;
        for (AudioDeviceInfo device : manager.getDevices(AudioManager.GET_DEVICES_INPUTS)) {
            if (device.getType() == AudioDeviceInfo.TYPE_BUILTIN_MIC) {
                builtin = device;
                break;
            }
        }
        if (builtin == null) {
            throw new IOException("Android 未列出内置麦克风。");
        }
        AudioRecord recorder = new AudioRecord(MediaRecorder.AudioSource.MIC, RATE, channel,
                                              coding, Math.max(minimum, RATE / 2));
        short[] samples = new short[RATE * SECONDS];
        try {
            if (recorder.getState() != AudioRecord.STATE_INITIALIZED) {
                throw new IOException("G12 麦克风未初始化。");
            }
            recorder.setPreferredDevice(builtin);
            recorder.startRecording();
            int offset = 0;
            while (session == generation && offset < samples.length) {
                int count = recorder.read(samples, offset, Math.min(320, samples.length - offset));
                if (count <= 0) {
                    throw new IOException("G12 麦克风读音失败。");
                }
                if (offset == 0) {
                    AudioDeviceInfo active = recorder.getRoutedDevice();
                    if (active == null || active.getType() != AudioDeviceInfo.TYPE_BUILTIN_MIC) {
                        throw new IOException("未能确认录音来自 G12 的内置麦克风。");
                    }
                    show(session, "现在说。麦克风录音约 4 秒。");
                }
                offset += count;
            }
        } finally {
            if (recorder.getRecordingState() == AudioRecord.RECORDSTATE_RECORDING) {
                recorder.stop();
            }
            recorder.release();
        }
        int byteCount = samples.length * 2;
        ByteBuffer wav = ByteBuffer.allocate(44 + byteCount).order(ByteOrder.LITTLE_ENDIAN);
        wav.put("RIFF".getBytes(StandardCharsets.US_ASCII)).putInt(36 + byteCount);
        wav.put("WAVEfmt ".getBytes(StandardCharsets.US_ASCII)).putInt(16);
        wav.putShort((short) 1).putShort((short) 1).putInt(RATE).putInt(RATE * 2);
        wav.putShort((short) 2).putShort((short) 16);
        wav.put("data".getBytes(StandardCharsets.US_ASCII)).putInt(byteCount);
        for (short sample : samples) {
            wav.putShort(sample);
        }
        return wav.array();
    }

    // 使用预先配对的证书验证导航主机身份。
    private SSLSocketFactory trustedServer() throws Exception {
        Certificate certificate = CertificateFactory.getInstance("X.509").generateCertificate(
                new ByteArrayInputStream(Base64.decode(SERVER_CERTIFICATE, Base64.DEFAULT)));
        KeyStore trust = KeyStore.getInstance(KeyStore.getDefaultType());
        trust.load(null);
        trust.setCertificateEntry("s10-nos", certificate);
        TrustManagerFactory managers = TrustManagerFactory.getInstance(TrustManagerFactory.getDefaultAlgorithm());
        managers.init(trust);
        SSLContext tls = SSLContext.getInstance("TLS");
        tls.init(null, managers.getTrustManagers(), null);
        return tls.getSocketFactory();
    }

    // 向导航主机查询录音状态或上传录音，并读取返回结果。
    private JSONObject request(SSLSocketFactory tls, String path, byte[] audio, String record) throws Exception {
        HttpsURLConnection connection = (HttpsURLConnection) new URL(SERVER + path).openConnection();
        connection.setSSLSocketFactory(tls);
        try {
            connection.setConnectTimeout(2000);
            connection.setReadTimeout(audio != null ? 18000 : 2000);
            connection.setInstanceFollowRedirects(false);
            connection.setRequestProperty("X-G12-Device", DEVICE_KEY);
            if (audio != null) {
                connection.setRequestMethod("POST");
                connection.setDoOutput(true);
                connection.setFixedLengthStreamingMode(audio.length);
                connection.setRequestProperty("Content-Type", "audio/wav");
                connection.setRequestProperty("X-G12-Record", record);
                try (OutputStream output = connection.getOutputStream()) {
                    output.write(audio);
                }
            }
            boolean ok = connection.getResponseCode() == 200;
            try (InputStream input = ok ? connection.getInputStream() : connection.getErrorStream()) {
                if (input == null) {
                    throw new IOException("请重新在机器人端启动测试。");
                }
                ByteArrayOutputStream bytes = new ByteArrayOutputStream();
                byte[] buffer = new byte[512];
                for (int count; (count = input.read(buffer)) != -1;) {
                    if (bytes.size() + count > 4096) {
                        throw new IOException("机器人端返回的数据超出预期。");
                    }
                    bytes.write(buffer, 0, count);
                }
                JSONObject reply = new JSONObject(bytes.toString("UTF-8"));
                if (!ok) {
                    throw new IOException(reply.optString("error", "上传失败"));
                }
                return reply;
            }
        } finally {
            connection.disconnect();
        }
    }
}
