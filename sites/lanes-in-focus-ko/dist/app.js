'use strict';

const scenes = studyCases.map(record => ({ title: record.title, weather: record.weather }));
const get = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const framePath = (index, layer) => studyCases[index].layers[layer];
const hour = index => String(studyCases[index].hour).padStart(2, '0') + ':00';
const press = (buttons, active) => buttons.forEach(button => button.setAttribute('aria-pressed', String(button === active)));

const heroButtons = all('[data-hero]');
heroButtons.forEach(button => button.addEventListener('click', () => {
  const index = Number(button.dataset.hero);
  const name = scenes[index].title;
  const img = get('hero-image');
  img.src = framePath(index, 'child');
  img.alt = name + ' 시뮬레이터 장면. r4가 예측한 차선을 표시했습니다.';
  get('hero-name').textContent = name;
  get('hero-time').textContent = hour(index) + ' · r4 성능 평가용 장면';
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
  button.setAttribute('aria-label', example.title + ' 살펴보기');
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
  get('compare-base').alt = name + ' · ' + baseLabel;
  get('compare-overlay').src = framePath(index, mode);
  get('compare-overlay').alt = name + ' · 같은 장면에 표시한 ' + label;
  get('layer-name').textContent = label;
  get('frame-time').textContent = hour(index) + ' · ' + scenes[index].weather;
  get('parent-iou').textContent = (record.parent_iou * 100).toFixed(2);
  get('child-iou').textContent = (record.child_iou * 100).toFixed(2);
  get('case-caption').textContent = '위치 A의 미리 정한 낮·밤 예시. ' +
    record.lane_GT_pixels.toLocaleString('en-US') + '개의 정답 차선 픽셀. 학습 전 r3와 학습 후 r4의 IoU를 100점 척도로 비교합니다.';
  const items = mode === 'errors' ? [['teal','정확히 찾은 차선'],['violet','놓친 차선'],['orange','잘못 찾은 차선']] : [['teal','차선 픽셀']];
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
  divider.setAttribute('aria-valuetext', divider.value + '% 왼쪽 화면');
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
