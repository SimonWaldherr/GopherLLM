export const listenFrameMS = 40;
export const pcmBytesPerMS = 32; // Mono PCM16 at 16 kHz.
export const maxListenMS = 8000;
export const followupMS = 3000;

const preRollMS = 320;
const startMS = 80;
const silenceMS = 520;

function audioRMS(frame) {
  const view = new DataView(frame);
  let sum = 0;
  let squares = 0;
  let count = 0;
  for (let i = 0; i + 1 < view.byteLength; i += 2) {
    const sample = view.getInt16(i, true);
    sum += sample;
    squares += sample * sample;
    count++;
  }
  // Remove DC offset so a quiet biased input does not hold the gate open.
  return Math.sqrt(Math.max(0, squares / count - (sum / count) ** 2));
}

export function joinFrames(frames, bytes) {
  const pcm = new Uint8Array(bytes);
  let offset = 0;
  for (const frame of frames) {
    pcm.set(frame instanceof Uint8Array ? frame : new Uint8Array(frame), offset);
    offset += frame.byteLength;
  }
  return pcm;
}

// Measure pauses in samples so segmentation is independent of worklet packet boundaries.
export class ListenAudio {
  position = 0;
  noise = 45;

  constructor() {
    this.reset();
  }

  reset() {
    this.preRoll = [];
    this.preRollBytes = 0;
    this.frames = null;
    this.bytes = 0;
    this.voiced = 0;
    this.quiet = 0;
    this.tooLong = false;
    this.steady = 0;
    this.steadyRMS = 0;
  }

  get candidateStart() {
    return this.frames ? this.start : this.position - this.voiced;
  }

  push(frame) {
    if (!frame.byteLength) return null;
    const duration = frame.byteLength / pcmBytesPerMS;
    this.position += duration;
    const rms = audioRMS(frame);
    const active = this.frames || this.tooLong;
    const threshold = active ? Math.max(90, this.noise * 1.8) : Math.max(130, this.noise * 2.8);
    const speaking = rms >= threshold;

    if (!active) {
      this.preRoll.push(frame);
      this.preRollBytes += frame.byteLength;
      while (this.preRoll.length > 1 && this.preRollBytes > preRollMS * pcmBytesPerMS) {
        this.preRollBytes -= this.preRoll.shift().byteLength;
      }
      if (!speaking) {
        this.voiced = 0;
        const weight = Math.min(1, duration / (rms > this.noise ? 400 : 220));
        this.noise = Math.max(25, this.noise + (rms - this.noise) * weight);
        return null;
      }
      this.voiced += duration;
      if (this.voiced < startMS) return null;
      this.start = this.position - this.voiced;
      this.frames = this.preRoll;
      this.preRoll = [];
      this.bytes = this.preRollBytes;
      return null;
    }

    this.quiet = speaking ? 0 : this.quiet + duration;
    if (this.tooLong) {
      // A low, steady background can be above the startup threshold before
      // there is a noise estimate. Recover without submitting the long clip.
      if (speaking && rms <= 512) {
        if (Math.abs(rms - this.steadyRMS) > Math.max(8, this.steadyRMS * 0.1)) {
          this.steady = 0;
          this.steadyRMS = rms;
        }
        this.steady += duration;
      } else {
        this.steady = 0;
      }
      if (this.quiet < silenceMS && this.steady < 1200) return null;
      if (this.steady >= 1200) this.noise = rms;
      this.reset();
      return {kind: 'ready'};
    }
    this.bytes += frame.byteLength;
    if (this.bytes > maxListenMS * pcmBytesPerMS) {
      // Silence before the size limit also counts toward reopening the gate.
      const quiet = this.quiet;
      this.reset();
      if (quiet < silenceMS) {
        this.tooLong = true;
        this.quiet = quiet;
      }
      return {kind: 'tooLong'};
    }
    this.frames.push(frame);
    if (this.quiet < silenceMS) return null;
    const candidate = {
      kind: 'clip', pcm: joinFrames(this.frames, this.bytes),
      start: this.start, end: this.position - this.quiet,
    };
    this.reset();
    return candidate;
  }
}

// Resubmit the verified wake audio with one nearby utterance. The server
// still recognizes an ordinary complete clip and checks the leading phrase.
export function wakeFollowupPCM(wake, candidate) {
  if (!canFollowWake(wake, candidate.start)) return candidate.pcm;
  const bytes = wake.pcm.byteLength + candidate.pcm.byteLength;
  if (bytes > maxListenMS * pcmBytesPerMS) return candidate.pcm;
  return joinFrames([wake.pcm, candidate.pcm], bytes);
}

export function canFollowWake(wake, start) {
  return Boolean(wake && start >= wake.end && start - wake.end <= followupMS);
}
