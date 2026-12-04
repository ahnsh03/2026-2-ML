'use strict';

const scenes = studyCases.map(record => ({ title: record.title, weather: record.weather }));
const get = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const framePath = (index, layer) => studyCases[index].layers[layer];
function hour(index) {
  const time = studyCases[index].hour;
  const period = time < 12 ? 'AM' : 'PM';
  return period + ' ' + String(time % 12 || 12).padStart(2, '0') + ':00';
}
const press = (buttons, active) => buttons.forEach(button => button.setAttribute('aria-pressed', String(button === active)));

const heroButtons = all('[data-hero]');
heroButtons.forEach(button => button.addEventListener('click', () => {
  const index = Number(button.dataset.hero);
  const name = scenes[index].title;
  const img = get('hero-image');
  img.src = framePath(index, 'child');
  get('hero-rgb').src = framePath(index, 'rgb');
  get('hero-rgb').alt = name + '의 원본 전방 영상';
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
  get('parent-iou').textContent = (record.pair.v6.iou * 100).toFixed(2) + ' / 100';
  get('child-iou').textContent = (record.pair.r3.iou * 100).toFixed(2) + ' / 100';
  const before = record.pair.v6;
  const after = record.pair.r3;
  const increase = (after.tp - before.tp) / before.tp * 100;
  const caption = get('case-caption');
  if (before.tp > 0) {
    const percent = document.createElement('strong');
    percent.className = 'case-increase';
    percent.classList.toggle('case-increase-high', increase >= 40);
    percent.textContent = increase.toLocaleString('ko-KR', {maximumFractionDigits: 1}) + '%';
    caption.replaceChildren(name + ' 장면에서 r3는 초기 v6보다 정답과 일치하는 차선을 ', percent, ' 더 찾았습니다.');
  } else {
    caption.textContent = name + ' 장면에서 초기 v6가 맞게 찾은 차선이 없어 증가율을 계산할 수 없습니다.';
  }
  const items = mode === 'r3errors' ? [['teal','정확히 찾은 차선'],['violet','놓친 차선'],['orange','잘못 찾은 차선']] : [['teal','표시한 차선']];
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

function textElement(tag, value) {
  const element = document.createElement(tag);
  element.textContent = value;
  return element;
}
for (const [version, dataset] of Object.entries(experimentDatasets)) {
  const article = document.createElement('article');
  article.append(textElement('h4', version));
  for (const [label, description] of [['학습', dataset.training], ['평가', dataset.evaluation]]) {
    article.append(textElement('strong', label), textElement('p', description));
  }
  if (dataset.conditions.length) {
    const table = document.createElement('table');
    table.append(textElement('caption', version + ' 날씨·시각별 영상 수'));
    const head = table.createTHead().insertRow();
    for (const label of ['날씨', '시각', '자료 구분', '장수']) head.append(textElement('th', label));
    const body = table.createTBody();
    for (const condition of dataset.conditions) {
      const row = body.insertRow();
      for (const value of [condition.weather, condition.time, condition.split, condition.count]) {
        row.append(textElement('td', value));
      }
    }
    article.append(table);
  }
  get('dataset-versions').append(article);
}
