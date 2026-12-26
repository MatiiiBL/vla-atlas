// The viewer's timing and request logic, without a DOM, so `node --test` can check it (playback.test.js).

// For async work that a newer request replaces: `const current = begin(); await ...; if (!current()) return;`
export function latestOnly() {
  let n = 0;
  return () => {
    const id = ++n;
    return () => id === n;
  };
}

// Which recorded step to show at a time in ms, playing from a given step.
export class Clock {
  constructor(fps) {
    this.fps = fps;
    this.start(0, 0);
  }

  start(step, now) {
    this.from = step;
    this.t0 = now;
  }

  // An animation frame's timestamp can be earlier than the performance.now() of the click that started playback.
  step(now, last) {
    const steps = Math.floor(((now - this.t0) / 1000) * this.fps + 1e-6);
    return Math.min(last, this.from + Math.max(0, steps));
  }
}

// "40 episodes per level", or "20–40 episodes per level" for a run stopped between levels.
export function episodesPerLevel(levels) {
  const n = levels.map((L) => L.n);
  const lo = Math.min(...n), hi = Math.max(...n);
  return `${lo === hi ? lo : `${lo}–${hi}`} episodes per level`;
}
