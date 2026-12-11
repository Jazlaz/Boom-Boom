class MicProcessor extends AudioWorkletProcessor {
  frame = new Float32Array(Math.round(sampleRate / 100));
  filled = 0;
  frameStart = 0;

  process(inputs) {
    const channel = inputs[0][0];
    if (!channel) return true;

    for (let offset = 0; offset < channel.length;) {
      if (this.filled === 0) this.frameStart = currentFrame + offset;
      const length = Math.min(this.frame.length - this.filled, channel.length - offset);
      this.frame.set(channel.subarray(offset, offset + length), this.filled);
      this.filled += length;
      offset += length;

      if (this.filled === this.frame.length) {
        const frame = this.frame;
        this.frame = new Float32Array(frame.length);
        this.filled = 0;
        this.port.postMessage({ samples: frame, time: this.frameStart / sampleRate }, [frame.buffer]);
      }
    }

    // Keep the output silent. Only the message port carries the microphone signal.
    return true;
  }
}

registerProcessor('boom-boom-mic', MicProcessor);
