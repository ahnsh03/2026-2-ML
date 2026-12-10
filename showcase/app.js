'use strict';

const get = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];

function markPressed(buttons, active) {
  for (const button of buttons) {
    button.setAttribute('aria-pressed', String(button === active));
  }
}

const viewNames = {camera: 'Camera image', prediction: 'Baseline prediction', reference: 'Reference markings'};
for (const figure of all('[data-scene]')) {
  const buttons = [...figure.querySelectorAll('[data-decision]')];
  const answer = figure.querySelector('.scene-answer');
  const views = [...answer.querySelectorAll('[data-view]')];
  const expected = figure.dataset.answer;
  const name = figure.querySelector('h4').textContent;

  function showLayer(button) {
    const layer = button.dataset.view;
    const image = figure.querySelector('img');
    image.src = 'assets/review/' + figure.dataset.scene + '/' + layer + '.webp';
    image.alt = name + ' · ' + viewNames[layer];
    markPressed(views, button);
  }

  figure.querySelector('.scene-decisions').hidden = false;
  for (const button of buttons) {
    button.addEventListener('click', () => {
      const correct = button.dataset.decision === expected;
      const action = expected === 'review' ? 'Review this frame.' : 'Skip this frame.';
      figure.querySelector('.scene-verdict').textContent = (correct ? 'Correct. ' : 'Not quite. ') + action;
      markPressed(buttons, button);
      if (answer.hidden) {
        answer.hidden = false;
        showLayer(answer.querySelector('[aria-pressed="true"]'));
      }
    });
  }
  for (const button of views) {
    button.addEventListener('click', () => showLayer(button));
  }
}

function setupResultTabs() {
  const picker = document.querySelector('.result-picker');
  const tabs = [...picker.querySelectorAll('a')];
  const panels = tabs.map(tab => get(tab.hash.slice(1)));

  function select(tab) {
    tabs.forEach((item, index) => {
      const active = item === tab;
      item.setAttribute('aria-selected', String(active));
      item.tabIndex = active ? 0 : -1;
      panels[index].hidden = !active;
    });
  }

  function selectFromHash() {
    const target = get(location.hash.slice(1));
    const index = panels.findIndex(panel => panel.contains(target));
    if (index >= 0) select(tabs[index]);
    else if (!target || target.id === 'results') select(tabs[0]);
  }

  picker.setAttribute('role', 'tablist');
  tabs.forEach((tab, index) => {
    const panel = panels[index];
    tab.setAttribute('role', 'tab');
    tab.setAttribute('aria-controls', panel.id);
    panel.setAttribute('role', 'tabpanel');
    panel.setAttribute('aria-labelledby', tab.id);
    panel.tabIndex = 0;
    tab.addEventListener('click', event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button !== 0) return;
      event.preventDefault();
      select(tab);
      if (location.hash !== tab.hash) history.pushState(null, '', tab.hash);
    });
    tab.addEventListener('keydown', event => {
      let next;
      switch (event.key) {
        case 'ArrowLeft': next = tabs[(index + tabs.length - 1) % tabs.length]; break;
        case 'ArrowRight': next = tabs[(index + 1) % tabs.length]; break;
        case 'Home': next = tabs[0]; break;
        case 'End': next = tabs[tabs.length - 1]; break;
        case ' ': next = tab; break;
        default: return;
      }
      event.preventDefault();
      next.focus();
      next.click();
    });
  });
  select(tabs[0]);
  selectFromHash();
  window.addEventListener('hashchange', selectFromHash);
}
setupResultTabs();

const layerNames = {baseline: 'Baseline', retrained: 'CURVE retrained', reference: 'Ground truth', rgb: 'Camera'};
const layerSelect = get('layers');
const divider = get('divider-control');
const sceneButtons = [];
let currentScene = studyCases[0];

function positionDivider() {
  const [left, right] = layerSelect.value.split('/');
  get('compare').style.setProperty('--cut', divider.value + '%');
  divider.setAttribute('aria-valuetext', divider.value + '% ' + layerNames[left] + ', ' + (100 - divider.value) + '% ' + layerNames[right]);
}

function showLayers() {
  const [left, right] = layerSelect.value.split('/');
  for (const [layer, imageId, labelId] of [[left, 'compare-base', 'base-name'], [right, 'compare-overlay', 'layer-name']]) {
    const img = get(imageId);
    img.src = 'assets/retraining/' + currentScene.slug + '/' + layer + '.webp';
    img.alt = currentScene.title + ' · ' + layerNames[layer];
    get(labelId).textContent = layerNames[layer];
  }
  positionDivider();
}

function laneIoU({tp, fp, fn}) {
  return tp / (tp + fp + fn);
}

function selectScene(example, button) {
  currentScene = example;
  get('frame-time').textContent = String(example.hour).padStart(2, '0') + ':00 · ' + example.weather;
  get('scene-title').textContent = example.title;
  get('case-caption').textContent = example.note;
  const baseline = laneIoU(example.baseline_counts);
  const retrained = laneIoU(example.retrained_counts);
  get('baseline-iou').textContent = (100 * baseline).toFixed(2) + '%';
  get('retrained-iou').textContent = (100 * retrained).toFixed(2) + '%';
  get('frame-gain').textContent = '+' + (100 * (retrained - baseline)).toFixed(2) + ' percentage points on this frame.';
  markPressed(sceneButtons, button);
  layerSelect.selectedIndex = 0;
  divider.value = divider.defaultValue;
  showLayers();
}

for (const example of studyCases) {
  const button = document.createElement('button');
  button.type = 'button';
  const img = new Image(192, 108);
  img.src = 'assets/retraining/' + example.slug + '/thumb.webp';
  img.loading = 'lazy';
  img.alt = '';
  button.append(img, document.createTextNode(example.title));
  button.addEventListener('click', () => selectScene(example, button));
  document.querySelector('.thumbs').append(button);
  sceneButtons.push(button);
}
selectScene(studyCases[0], sceneButtons[0]);
layerSelect.addEventListener('change', showLayers);
divider.addEventListener('input', positionDivider);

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
