'use strict';

const scenes = [
  { title: 'Sunny midday', weather: 'Sunny' },
  { title: 'Rainy morning', weather: 'Rainy' },
  { title: 'Snowy night', weather: 'Snowy' },
  { title: 'Foggy dawn', weather: 'Foggy' },
  { title: 'Largest gain', weather: 'Cloudy' },
  { title: 'Largest regression', weather: 'Cloudy' }
];
const get = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const framePath = (index, layer) => 'assets/' + studyCases[index].case + '-' + layer + '.webp';
const hour = index => String(studyCases[index].hour).padStart(2, '0') + ':00';
const press = (buttons, active) => buttons.forEach(button => button.setAttribute('aria-pressed', String(button === active)));

const heroButtons = all('[data-hero]');
heroButtons.forEach(button => button.addEventListener('click', () => {
  const index = Number(button.dataset.hero);
  const name = index === 5 ? 'Cloudy dawn' : scenes[index].title;
  const img = get('hero-image');
  img.src = framePath(index, 'r3');
  img.alt = name + ' simulator frame with r3 lane pixels highlighted in turquoise.';
  get('hero-name').textContent = name;
  get('hero-time').textContent = hour(index) + ' · Confirmation frame';
  press(heroButtons, button);
}));

const scene = get('scene');
const layer = get('layer');
const baseLayer = get('base-layer');
const thumbs = document.querySelector('.thumbs');
const sceneButtons = scenes.map((example, index) => {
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
  const name = scenes[index].title;
  const mode = layer.value;
  const label = layer.selectedOptions[0].textContent;
  const baseLabel = baseLayer.selectedOptions[0].textContent;
  get('base-name').textContent = baseLabel;
  get('compare-base').src = framePath(index, baseLayer.value);
  get('compare-base').alt = name + ' with ' + baseLabel.toLowerCase();
  get('compare-overlay').src = framePath(index, mode);
  get('compare-overlay').alt = name + ' with ' + label.toLowerCase() + ' on the same frame';
  get('layer-name').textContent = label;
  get('frame-time').textContent = hour(index) + ' · ' + scenes[index].weather;
  get('r2-iou').textContent = (record.parent_iou * 100).toFixed(2);
  get('r3-iou').textContent = (record.child_iou * 100).toFixed(2);
  get('case-caption').textContent = (index < 4 ? 'Fixed condition midpoint. ' : 'Post-evaluation extreme. ') +
    record.lane_GT_pixels.toLocaleString('en-US') + ' labeled lane pixels. IoU is shown on a 0–100 scale.';
  const items = mode === 'errors' ? [['teal','Correct lane'],['violet','Missed lane'],['orange','False lane']] : [['teal','Lane pixels']];
  get('legend').replaceChildren(...items.map(([color, text]) => {
    const span = document.createElement('span');
    const key = document.createElement('i');
    key.className = color;
    span.append(key, document.createTextNode(text));
    return span;
  }));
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
const originalVideo = video.querySelector('source').src;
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
if ('IntersectionObserver' in window && location.protocol !== 'file:') {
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
  if (location.protocol !== 'file:') {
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
