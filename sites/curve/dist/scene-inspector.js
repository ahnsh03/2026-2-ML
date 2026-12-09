(() => {
  const root = document.getElementById('frame-inspector');
  const get = id => document.getElementById(id);
  const scores = JSON.parse(get('frame-score-data').textContent);
  const gallery = [...root.querySelectorAll('.frame-gallery button')];
  const photo = get('frame-photo');
  const pair = get('frame-pair');
  const split = get('frame-split');
  const zoom = get('scene-zoom');
  const verdict = get('frame-verdict');
  let activeButton = gallery[0];
  let scene;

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
    const [left, right] = pair.value.split('-');
    function setLayer(side, key) {
      const img = get('frame-' + side);
      const [label, src] = layers[key];
      if (img.getAttribute('src') !== src) img.src = src;
      img.alt = activeButton.textContent.trim() + ' — ' + label;
      get(side + '-tag').textContent = label;
    }
    setLayer('left', left);
    setLayer('right', right);
    photo.classList.toggle('enlarged', zoom.checked);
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
    pair.selectedIndex = 0;
    zoom.checked = false;
    split.value = split.defaultValue;
    get('frame-guess').hidden = false;
    get('frame-result').hidden = true;
    paint();
  }

  function reveal(guess) {
    const row = scores[scene.dataset.record];
    get('frame-estimate').textContent = row.estimated_iou.toFixed(3);
    get('frame-measure').textContent = row.measured_iou.toFixed(3);
    const answer = row.important_error ? 'Review this frame.' : 'Skip for now.';
    const correct = guess === (row.important_error ? 'Review' : 'Pass');
    verdict.dataset.outcome = guess ? (correct ? 'correct' : 'incorrect') : 'revealed';
    verdict.textContent = guess ? (correct ? 'Correct! ' : 'Not quite. ') + answer : answer;
    get('frame-guess').hidden = true;
    get('frame-result').hidden = false;
  }

  gallery.forEach(button => button.addEventListener('click', () => selectScene(button)));
  root.querySelectorAll('[data-guess]').forEach(button => button.addEventListener('click', () => {
    reveal(button.dataset.guess);
    verdict.focus({preventScroll: true});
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
    if (target === button) {
      button.scrollIntoView();
    } else {
      reveal('');
      verdict.scrollIntoView();
    }
  }

  selectScene(activeButton);
  root.hidden = false;
  window.addEventListener('hashchange', openLinkedScene);
  openLinkedScene();
})();
