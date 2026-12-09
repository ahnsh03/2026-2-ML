'use strict';

const get = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const framePath = (index, layer) => 'assets/frames/' + studyCases[index].case + '-' + layer + '.webp';
const hour = index => String(studyCases[index].hour).padStart(2, '0') + ':00';
const press = (buttons, active) => buttons.forEach(button => button.setAttribute('aria-pressed', String(button === active)));

const scene = get('scene');
const layer = get('layer');
const baseLayer = get('base-layer');
const thumbs = document.querySelector('.thumbs');
const sceneButtons = studyCases.map((example, index) => {
  const button = document.createElement('button');
  button.type = 'button';
  button.title = example.title;
  button.setAttribute('aria-label', 'Inspect ' + example.title.toLowerCase());
  const thumb = new Image(640, 360);
  thumb.loading = 'lazy';
  thumb.src = framePath(index, 'rgb');
  thumb.alt = '';
  button.append(thumb);
  button.addEventListener('click', () => {
    scene.value = index;
    updateFrame();
  });
  thumbs.append(button);
  return button;
});
function updateFrame() {
  const index = Number(scene.value);
  const record = studyCases[index];
  const name = record.title;
  const mode = layer.value;
  const label = layer.selectedOptions[0].textContent;
  const baseLabel = baseLayer.selectedOptions[0].textContent;
  get('base-name').textContent = baseLabel;
  get('compare-base').src = framePath(index, baseLayer.value);
  get('compare-base').alt = name + ' with ' + baseLabel.toLowerCase();
  get('compare-overlay').src = framePath(index, mode);
  get('compare-overlay').alt = name + ' with ' + label.toLowerCase() + ' on the same frame';
  get('layer-name').textContent = label;
  get('frame-time').textContent = hour(index) + ' · ' + record.weather;
  get('baseline-iou').textContent = (record.baseline_iou * 100).toFixed(2) + '%';
  get('gpr3-iou').textContent = (record.gpr3_iou * 100).toFixed(2) + '%';
  const showGain = mode === 'gpr3';
  const showGT = mode === 'gt' || baseLayer.value === 'gt';
  get('frame-scores').hidden = !(showGain || showGT);
  get('gpr3-score').hidden = !showGain;
  if (showGain) {
    const gain = (100 * (record.gpr3_iou - record.baseline_iou)).toFixed(2);
    get('case-caption').textContent = 'GPr3 gained ' + gain + ' percentage points on this frame.';
  } else if (showGT) {
    get('case-caption').textContent = 'The reference mask contains ' +
      record.lane_GT_pixels.toLocaleString('en-US') + ' labeled lane pixels. Choose GPr3 to compare both scores.';
  } else {
    get('case-caption').textContent = 'Choose Ground truth to inspect the reference mask, or GPr3 to compare the predictions.';
  }
  press(sceneButtons, sceneButtons[index]);
}
scene.addEventListener('change', updateFrame);
layer.addEventListener('change', updateFrame);
baseLayer.addEventListener('change', updateFrame);
updateFrame();
const divider = get('divider-control');
divider.addEventListener('input', () => {
  get('compare').style.setProperty('--cut', divider.value + '%');
  divider.setAttribute('aria-valuetext', divider.value + ' percent left view');
});

const resultButtons = all('[data-result]');
function showResult(button) {
  press(resultButtons, button);
  for (const control of resultButtons) get('result-' + control.dataset.result).hidden = control !== button;
}
resultButtons.forEach(button => {
  button.setAttribute('aria-controls','result-' + button.dataset.result);
  button.addEventListener('click', () => showResult(button));
});
showResult(resultButtons.find(b => '#result-' + b.dataset.result === location.hash) || resultButtons[0]);

const video = get('video');
const originalVideo = [...video.querySelectorAll('source')].find(source => video.canPlayType(source.type))?.src;
let playableClip;
let latestRequest = 0;

// A local media URL supports chapter seeking on hosts that serve whole MP4 files.
function prepareClip() {
  if (!playableClip) {
    playableClip = fetch(originalVideo)
      .then(response => {
        if (!response.ok) throw new Error('Video download failed');
        return response.blob();
      })
      .then(blob => new Promise((resolve, reject) => {
        const wasPlaying = !video.paused;
        const position = video.currentTime;
        const ready = () => {
          cleanup();
          if (position > 0) video.currentTime = position;
          if (wasPlaying) video.play().catch(() => video.focus());
          resolve();
        };
        const failed = () => { cleanup(); reject(new Error('Video unavailable')); };
        function cleanup() {
          video.removeEventListener('loadedmetadata', ready);
          video.removeEventListener('error', failed);
        }
        video.addEventListener('loadedmetadata', ready);
        video.addEventListener('error', failed);
        video.preload = 'auto';
        video.src = URL.createObjectURL(blob);
        video.load();
      }))
      .catch(error => {
        playableClip = undefined;
        if (video.src.startsWith('blob:')) URL.revokeObjectURL(video.src);
        video.removeAttribute('src');
        video.load();
        throw error;
      });
  }
  return playableClip;
}
if (originalVideo && 'IntersectionObserver' in window && location.protocol !== 'file:') {
  const nearDemo = new IntersectionObserver(entries => {
    if (entries.some(entry => entry.isIntersecting)) {
      nearDemo.disconnect();
      prepareClip().catch(() => {});
    }
  }, { rootMargin: '480px' });
  nearDemo.observe(video);
}
all('[data-seek]').forEach(button => button.addEventListener('click', async () => {
  const request = ++latestRequest;
  if (originalVideo && location.protocol !== 'file:') {
    try { await prepareClip(); } catch { video.focus(); }
  }
  if (request !== latestRequest) return;
  const playChapter = () => {
    if (request !== latestRequest) return;
    video.currentTime = Number(button.dataset.seek);
    video.play().catch(() => video.focus());
  };
  if (video.readyState >= 1) playChapter();
  else {
    video.addEventListener('loadedmetadata', playChapter, { once: true });
    video.load();
  }
}));
