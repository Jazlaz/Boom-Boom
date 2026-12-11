import { createMicHighPass } from './mic-high-pass';
import processorUrl from './mic-processor.js?url&no-inline';

const registeredWorklets = new WeakMap<AudioContext, Promise<void>>();

export class Microphone {
  private closed = false;
  private stream?: MediaStream;
  private source?: MediaStreamAudioSourceNode;
  private node?: AudioWorkletNode;
  constructor(private readonly constraints: Pick<MediaTrackConstraints, 'echoCancellation'> = {}) {}

  get inputLatency(): number {
    const settings: (MediaTrackSettings & { latency?: number }) | undefined =
      this.stream?.getAudioTracks()[0]?.getSettings();
    const latency = settings?.latency ?? 0;
    return Number.isFinite(latency) ? Math.max(0, latency) : 0;
  }

  async start(
    enableAudio: () => Promise<AudioContext>,
    onFrame: (frame: Float32Array, sampleRate: number, time: number) => void,
    onInterrupted: () => void,
  ): Promise<AudioContext | undefined> {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('Microphone access requires HTTPS or a local preview.');
    }

    const audio = enableAudio();
    const input = navigator.mediaDevices.getUserMedia({ audio: {
      channelCount: { ideal: 1 },
      autoGainControl: { ideal: false },
      noiseSuppression: { ideal: false },
      ...this.constraints,
    } }).then((stream) => {
      for (const track of stream.getTracks()) {
        if (this.closed) track.stop();
        else track.addEventListener('ended', onInterrupted, { once: true });
      }
      if (!this.closed) this.stream = stream;
      return stream;
    });

    const [context, stream] = await Promise.all([audio, input]);
    if (this.closed) return;
    if (!context.audioWorklet) throw new Error('Try a browser that supports microphone recording.');

    let registration = registeredWorklets.get(context);
    if (!registration) {
      registration = context.audioWorklet.addModule(processorUrl).catch((error: unknown) => {
        registeredWorklets.delete(context);
        throw error;
      });
      registeredWorklets.set(context, registration);
    }
    await registration;
    if (this.closed) return;

    this.source = context.createMediaStreamSource(stream);
    this.node = new AudioWorkletNode(context, 'boom-boom-mic', {
      channelCount: 1,
      channelCountMode: 'explicit',
      outputChannelCount: [1],
    });
    this.node.addEventListener('processorerror', onInterrupted, { once: true });
    const highPass = createMicHighPass(context.sampleRate);
    this.node.port.onmessage = (event: MessageEvent<{ samples: Float32Array; time: number }>) => {
      if (this.closed) return;
      const { samples, time } = event.data;
      highPass(samples);
      onFrame(samples, context.sampleRate, time);
    };
    this.source.connect(this.node);
    this.node.connect(context.destination);
    return context;
  }

  stop(): void {
    this.closed = true;
    this.source?.disconnect();
    this.node?.disconnect();
    this.node?.port.close();
    for (const track of this.stream?.getTracks() ?? []) track.stop();
  }
}

export function microphoneError(error: unknown): string {
  if (error instanceof DOMException) {
    if (error.name === 'NotAllowedError') return 'Microphone access was blocked. Allow it in your browser and try again.';
    if (error.name === 'NotFoundError') return 'No microphone was found. Connect one and try again.';
    if (error.name === 'NotReadableError') return 'The microphone is unavailable. Check your system input and try again.';
  }
  return error instanceof Error && !(error instanceof DOMException)
    ? error.message
    : 'Could not start recording. Check your microphone and try again.';
}
