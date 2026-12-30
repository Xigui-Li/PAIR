const cases = {
  "ns": {
    "case": 0,
    "seed": 42,
    "variable": "Speed",
    "steps": [
      1,
      10,
      50,
      100
    ],
    "max": 100,
    "range": [
      "0",
      "2.125",
      "4.25"
    ]
  },
  "rd": {
    "case": 922,
    "seed": 43,
    "variable": "Activator",
    "steps": [
      1,
      10,
      50,
      99
    ],
    "max": 99,
    "range": [
      "\u22120.5",
      "0",
      "0.5"
    ]
  },
  "acoustic": {
    "case": 10,
    "seed": 43,
    "variable": "Speed",
    "steps": [
      1,
      10,
      50,
      100
    ],
    "max": 100,
    "range": [
      "0",
      "0.3",
      "0.6"
    ]
  }
};
const taskButtons = Array.from(document.querySelectorAll('[data-task]'));
const stepButtons = Array.from(document.querySelectorAll('.steps button'));
const fields = document.querySelector('.fields');
const images = Array.from(fields.querySelectorAll('img'));
const play = document.getElementById('play');
const timeline = document.getElementById('timeline');
const counter = document.getElementById('counter');
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
const frameMs = 1000 / 20;
let current, step, timer, nextFrame, playing = false, generation = 0;
let autoPlay = !reducedMotion.matches;

function seek(t) {
  const item = cases[current];
  step = Math.min(item.max, Math.max(1,t));
  fields.style.setProperty('--col', -((step - 1) % 10) * 10 + '%');
  fields.style.setProperty('--row', -Math.floor((step - 1) / 10) * 10 + '%');
  counter.textContent = step + ' / ' + item.max;
  timeline.value = step;
  timeline.style.setProperty('--progress', (step - 1) / (item.max - 1) * 100 + '%');
  stepButtons.forEach((b, i) => b.setAttribute('aria-pressed', String(item.steps[i] === step)));
}
function pause() {
  cancelAnimationFrame(timer);
  playing = false;
  play.textContent = 'Play';
  play.setAttribute('aria-label','Play rollout');
}
function tick(now) {
  if (!playing) return;
  if (now >= nextFrame) {
    const advance = 1 + Math.floor((now - nextFrame) / frameMs);
    seek((step - 1 + advance) % cases[current].max + 1);
    nextFrame += advance * frameMs;
  }
  timer = requestAnimationFrame(tick);
}
function start(restart) {
  pause();
  if (restart && step === cases[current].max) seek(1);
  playing = true;
  play.textContent = 'Pause';
  play.setAttribute('aria-label','Pause rollout');
  nextFrame = performance.now() + frameMs;
  timer = requestAnimationFrame(tick);
}
async function loadTask(button) {
  const run = ++generation;
  const id = button.dataset.task;
  const item = cases[id];
  const selected = current ? cases[current].steps.indexOf(step) : (autoPlay ? 0 : 3);
  const position = selected >= 0 ? item.steps[selected] : Math.min(step,item.max);
  pause();
  play.disabled = timeline.disabled = true;
  stepButtons.forEach(b => { b.disabled = true; });
  document.querySelector('#case').textContent = 'Loading ' + button.textContent + '…';
  try {
    const sources = images.map(img => {
      const src = 'assets/rollouts/' + id + '-' + img.id + '.webp';
      return window.embeddedImages?.[src] || src;
    });
    await Promise.all(sources.map(src => {
      const img = new Image();
      img.src = src;
      return img.decode();
    }));
    if (run !== generation) return;
    current = id;
    document.getElementById('forecasts').dataset.field = id;
    document.getElementById('observation').textContent = {
      ns: 'At step 100, look just above the center. PAIR retains the low-speed core and the arc of faster flow around it.',
      rd: 'Watch the small blue patch inside the red arc, just right of center. At step 99 it is still visible in the reference and PAIR forecasts.',
      acoustic: 'At step 100, compare the region above the horizontal interface. U-Net predicts a broad area of high speed where the reference and PAIR show low speed.'
    }[id];
    taskButtons.forEach(b => b.setAttribute('aria-pressed', String(b === button)));
    timeline.max = item.max;
    stepButtons.forEach((b,i) => { b.textContent = item.steps[i]; });
    images.forEach((img,i) => {
      img.src = sources[i];
      img.classList.add('film');
      img.alt = img.closest('figure').querySelector('figcaption').textContent + ' · ' + button.textContent + ' ' + item.variable.toLowerCase();
    });
    document.querySelector('#case').textContent =
      button.textContent + '  ·  Case ' + item.case + '  ·  Seed ' + item.seed;
    document.querySelector('#quantity').textContent = item.variable;
    // All frames in a task share the same normalization and colorbar.
    ['low', 'middle', 'high'].forEach((tick, i) => {
      document.getElementById(tick).textContent = item.range[i];
    });
    seek(position);
    if (autoPlay) start(false);
  } catch {
    if (run === generation) document.querySelector('#case').textContent = 'Could not load the rollout. Select the task again to retry.';
  } finally {
    if (run === generation && current) {
      play.disabled = timeline.disabled = false;
      stepButtons.forEach(b => { b.disabled = false; });
    }
  }
}
function stopPlayback() {
  autoPlay = false;
  pause();
}
play.addEventListener('click', () => {
  if (playing) stopPlayback();
  else {
    autoPlay = true;
    start(true);
  }
});
timeline.addEventListener('input', () => { stopPlayback(); seek(Number(timeline.value)); });
taskButtons.forEach(b => b.addEventListener('click', () => loadTask(b)));
stepButtons.forEach((b,i) => b.addEventListener('click', () => { stopPlayback(); seek(cases[current].steps[i]); }));
// Browsers suspend animation frames in background tabs. Reset the clock on return.
document.addEventListener('visibilitychange', () => {
  if (playing && !document.hidden) nextFrame = performance.now() + frameMs;
});
reducedMotion.addEventListener('change', () => { if (reducedMotion.matches) stopPlayback(); });
loadTask(taskButtons[0]);

for (const img of fields.querySelectorAll('figure div')) {
  img.addEventListener('pointermove', event => {
    const r = img.getBoundingClientRect();
    fields.style.setProperty('--x', (event.clientX - r.left) / r.width * 100 + '%');
    fields.style.setProperty('--y', (event.clientY - r.top) / r.height * 100 + '%');
    fields.classList.add('tracking');
  });
  img.addEventListener('pointerleave', () => fields.classList.remove('tracking'));
}

for (const button of document.querySelectorAll('[data-copy]')) {
  const label = button.textContent;
  button.addEventListener('click', async () => {
    const block = document.getElementById(button.dataset.copy);
    try {
      await navigator.clipboard.writeText(block.textContent);
      button.textContent = 'Copied';
    } catch {
      const selection = window.getSelection();
      selection.selectAllChildren(block);
      button.textContent = document.execCommand('copy') ? 'Copied' : 'Select and copy';
      if (button.textContent === "Copied") selection.removeAllRanges();
    }
    setTimeout(() => { button.textContent = label; }, 1800);
  });
}
