// Each input frame is 10 ms. Keep the attack and release around the detected word.
const calibrationFrames = 35;
const leadFrames = 6;
const tailFrames = 5;
const minVoicedFrames = 4;
const maxWordFrames = 120;

type Detection = { kind: 'ready' | 'short' | 'long' } | {
  kind: 'take';
  samples: Float32Array<ArrayBuffer>;
  onsetTime: number;
  startTime: number;
  endTime: number;
};

function rms(frame: Float32Array): number {
  let energy = 0;
  for (const sample of frame) energy += sample * sample;
  return Math.sqrt(energy / frame.length);
}

function joinFrames(frames: Float32Array[]): Float32Array<ArrayBuffer> {
  const samples = new Float32Array(frames.reduce((length, frame) => length + frame.length, 0));
  let offset = 0;
  for (const frame of frames) {
    samples.set(frame, offset);
    offset += frame.length;
  }
  return samples;
}

export class WordDetector {
  private readonly calibration: number[] = [];
  private readonly lead: Float32Array[] = [];
  private floor?: number;
  private onset = 0;
  private release = 0;
  private word: Float32Array[] = [];
  private voiced = 0;
  private quiet = 0;
  private waitingForGap = false;
  private onsetTime = 0;
  private startTime = 0;

  constructor(private readonly gapFrames = 17, private readonly noiseFloorScale = 1, roomNoise?: number) {
    if (roomNoise !== undefined) this.setFloor(roomNoise);
  }

  get roomNoise(): number | undefined {
    return this.floor;
  }

  private setFloor(floor: number): void {
    this.floor = floor;
    // Keep both thresholds above steady room noise so a word can still end at low settings.
    this.onset = Math.max(floor * 1.4, Math.max(0.006, floor * 3) * this.noiseFloorScale);
    this.release = Math.max(floor * 1.2, Math.max(0.003, floor * 1.8) * this.noiseFloorScale);
  }

  get pendingOnset(): number | undefined {
    return this.word.length && this.voiced >= minVoicedFrames ? this.onsetTime : undefined;
  }

  push(frame: Float32Array, time = 0, frameDuration = 0.01): Detection | undefined {
    const level = rms(frame);
    if (this.floor === undefined) {
      this.calibration.push(level);
      if (this.calibration.length !== calibrationFrames) return;

      // The lower quartile avoids using a brief bump as the room's noise floor.
      const floor = this.calibration.sort((a, b) => a - b)[Math.floor(calibrationFrames / 4)];
      this.setFloor(floor);
      return { kind: 'ready' };
    }

    if (this.waitingForGap) {
      this.quiet = level < this.release ? this.quiet + 1 : 0;
      if (this.quiet >= this.gapFrames) this.waitingForGap = false;
      return;
    }

    if (this.word.length === 0) {
      if (level < this.onset) {
        this.lead.push(frame);
        if (this.lead.length > leadFrames) this.lead.shift();
        return;
      }
      this.startTime = time - this.lead.length * frameDuration;
      this.word = this.lead.splice(0);
      this.onsetTime = time;
      this.voiced = 0;
      this.quiet = 0;
    }

    this.word.push(frame);
    this.quiet = level < this.release ? this.quiet + 1 : 0;
    if (level >= this.release) this.voiced += 1;

    if (this.quiet >= this.gapFrames) {
      // Only carry quiet frames into the lead-in of the next word.
      this.lead.push(...this.word.slice(-Math.min(leadFrames, this.gapFrames)));
      const end = this.word.length - this.gapFrames + Math.min(tailFrames, this.gapFrames);
      const clipped = this.word.slice(0, end);
      this.word.length = 0;
      return this.voiced >= minVoicedFrames
        ? {
          kind: 'take', samples: joinFrames(clipped), onsetTime: this.onsetTime,
          startTime: this.startTime, endTime: this.startTime + end * frameDuration,
        }
        : { kind: 'short' };
    }

    if (this.word.length - this.quiet > leadFrames + maxWordFrames) {
      this.word.length = 0;
      this.waitingForGap = true;
      return { kind: 'long' };
    }
  }
}
