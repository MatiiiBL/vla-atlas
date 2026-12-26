import test from "node:test";
import assert from "node:assert/strict";
import { Clock, episodesPerLevel, latestOnly } from "./playback.js";

test("only the last of several overlapping requests is applied", async () => {
  const begin = latestOnly();
  const shown = [];
  const open = async (id, ms) => {
    const current = begin();
    await new Promise((r) => setTimeout(r, ms));
    if (current()) shown.push(id);
  };
  await Promise.all([open("slow, clicked first", 30), open("fast, clicked second", 5)]);
  assert.deepEqual(shown, ["fast, clicked second"]);
});

test("the clock plays 20 recorded steps a second and stops at the last", () => {
  const c = new Clock(20);
  c.start(0, 1000);
  assert.equal(c.step(1000, 280), 0);
  assert.equal(c.step(1049, 280), 0);
  assert.equal(c.step(1050, 280), 1);
  assert.equal(c.step(2000, 280), 20);
  assert.equal(c.step(99999, 280), 280);
});

test("playback resumes at exactly the step it was moved to", () => {
  const c = new Clock(20);
  for (let s = 0; s <= 280; s++) {
    c.start(s, 1234.567 + s / 3);
    assert.equal(c.step(1234.567 + s / 3, 280), s);
    assert.equal(c.step(1234.567 + s / 3 + 50, 280), Math.min(280, s + 1));
  }
});

test("a frame stamped before the click does not go back a step", () => {
  const c = new Clock(20);
  c.start(0, 1000);
  assert.equal(c.step(992, 280), 0); // was -1: a pose before the recording
  c.start(57, 1000);
  assert.equal(c.step(992, 280), 57);
});

test("a run stopped between levels says how many episodes each has", () => {
  assert.equal(episodesPerLevel([{ n: 40 }, { n: 40 }]), "40 episodes per level");
  assert.equal(episodesPerLevel([{ n: 40 }, { n: 20 }, { n: 0 }]), "0–40 episodes per level");
});
