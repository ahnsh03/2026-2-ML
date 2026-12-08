(() => {
  const root = document.getElementById('frame-inspector');
  const get = id => document.getElementById(id);
  const scores = JSON.parse(get('frame-score-data').textContent);
  const gallery = [...root.querySelectorAll('.frame-gallery button')];
  const photo = get('frame-photo');
  const pair = get('frame-pair');
  const split = get('frame-split');
  const zoom = get('scene-zoom');
  let activeButton = gallery[0];
  let scene;
  let revealed = false;

  function positionDivider() {
    photo.style.setProperty('--cut', split.value + '%');
    split.setAttribute('aria-valuetext', split.value + '% ' + get('left-tag').textContent);
  }

  function paint() {
    const thumbnail = activeButton.querySelector('img');
    const folder = new URL('.', thumbnail.src);
    const layers = {
      camera: ['Camera RGB', thumbnail.src],
      prediction: ['Baseline', new URL(scene.dataset.prediction, folder).href],
      reference: ['Ground truth', new URL(scene.dataset.reference, folder).href],
    };
    const [left, right] = revealed ? pair.value.split('-') : ['camera'];
    function setLayer(side, key) {
      const img = get('frame-' + side);
      const [label, src] = layers[key];
      if (img.getAttribute('src') !== src) img.src = src;
      img.alt = activeButton.textContent.trim() + ' — ' + label;
      get(side + '-tag').textContent = label;
    }
    setLayer('left', left);
    if (revealed) {
      setLayer('right', right);
      const row = scores[scene.dataset.record];
      get('frame-estimate').textContent = row.estimated_iou.toFixed(3);
      get('frame-measure').textContent = row.measured_iou.toFixed(3);
    }
    photo.querySelector('.inspector-overlay').hidden = !revealed;
    photo.querySelector('.frame-divider').hidden = !revealed;
    get('right-tag').hidden = split.hidden = !revealed;
    get('frame-controls').hidden = get('frame-help').hidden = !revealed;
    get('frame-guess').hidden = revealed;
    get('frame-result').hidden = !revealed;
    photo.classList.toggle('enlarged', zoom.checked && revealed);
    positionDivider();
  }

  function selectScene(button) {
    activeButton = button;
    scene = get(button.getAttribute('aria-controls'));
    gallery.forEach(item => {
      const active = item === button;
      item.setAttribute('aria-pressed', String(active));
      get(item.getAttribute('aria-controls')).hidden = !active;
    });
    revealed = false;
    pair.selectedIndex = 0;
    zoom.checked = false;
    split.value = '50';
    get('frame-announcement').textContent = '';
    paint();
  }

  function reveal(guess) {
    revealed = true;
    const choice = get('frame-choice');
    choice.hidden = !guess;
    choice.textContent = guess ? 'Your choice · ' + guess : '';
    paint();
    get('frame-announcement').textContent = scene.textContent.trim() + ' GP estimate ' +
      get('frame-estimate').textContent + '. Measured IoU ' + get('frame-measure').textContent + '.';
  }

  gallery.forEach(button => button.addEventListener('click', () => selectScene(button)));
  root.querySelectorAll('[data-guess]').forEach(button => button.addEventListener('click', () => {
    reveal(button.dataset.guess ? button.textContent.trim() : '');
    split.focus({preventScroll: true});
  }));
  get('frame-reset').addEventListener('click', () => {
    selectScene(activeButton);
    root.querySelector('[data-guess]').focus({preventScroll: true});
  });
  pair.addEventListener('change', paint);
  zoom.addEventListener('change', paint);
  split.addEventListener('input', positionDivider);

  function openLinkedScene() {
    const target = get(location.hash.slice(1));
    if (!target || !root.contains(target)) return;
    const button = gallery.find(item => item === target || get(item.getAttribute('aria-controls')).contains(target));
    if (!button) return;
    selectScene(button);
    if (target !== button) reveal('');
    target.scrollIntoView();
  }

  selectScene(activeButton);
  root.hidden = false;
  window.addEventListener('hashchange', openLinkedScene);
  openLinkedScene();
})();
