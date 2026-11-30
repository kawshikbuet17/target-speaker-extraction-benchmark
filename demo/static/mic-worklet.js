// Captures mono mic audio, resamples to 16 kHz, posts Float32Array frames of 640 samples (40 ms).
class MicCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.pos = 0;
    this.buf = new Float32Array(640);
    this.n = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    // linear-interpolation resampler, state carried across blocks via this.pos / this.last
    let i = this.pos;
    while (i < ch.length - 1) {
      const k = Math.floor(i), f = i - k;
      this.buf[this.n++] = ch[k] * (1 - f) + ch[k + 1] * f;
      if (this.n === 640) {
        this.port.postMessage(this.buf.slice(0));
        this.n = 0;
      }
      i += this.ratio;
    }
    this.pos = i - (ch.length - 1);
    return true;
  }
}
registerProcessor("mic-capture", MicCapture);
