(() => {
  const root = document.getElementById('frame-inspector');
  const get = id => document.getElementById(id);
  const scores = JSON.parse(get('frame-score-data').textContent);
  const gallery = [...root.querySelectorAll('.frame-gallery button')];
  const photo = get('frame-photo');
  const pair = get('frame-pair');
  const reference = get('frame-reference');
  const split = get('frame-split');
  const zoom = get('scene-zoom');
  const audit = get('label-audit');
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
    const corrected = scene.dataset.corrected && reference.value === 'corrected';
    const layers = {
      camera: ['Camera RGB', thumbnail.src],
      prediction: ['Baseline', new URL(scene.dataset.prediction, folder).href],
      reference: [scene.dataset.corrected ? (corrected ? 'Corrected GT' : 'Original GT') : 'Ground truth',
        new URL(corrected ? scene.dataset.corrected : scene.dataset.reference, folder).href],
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
      const measured = corrected ? row.reviewed_measured_iou : (row.original_measured_iou ?? row.measured_iou);
      get('frame-measure').textContent = measured.toFixed(3);
      get('frame-measure-label').textContent = scene.dataset.corrected ? 'Measured · ' + layers.reference[0] : 'Measured IoU';
    }
    photo.querySelector('.inspector-overlay').hidden = !revealed;
    photo.querySelector('.frame-divider').hidden = !revealed;
    get('right-tag').hidden = split.hidden = !revealed;
    get('frame-controls').hidden = get('frame-help').hidden = !revealed;
    get('junction-reference').hidden = !revealed || !scene.dataset.corrected;
    audit.hidden = !revealed || !scene.dataset.corrected;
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
    pair.selectedIndex = reference.selectedIndex = 0;
    zoom.checked = audit.open = false;
    split.value = '50';
    get('frame-announcement').textContent = '';
    paint();
  }

  function reveal(guess) {
    revealed = true;
    const choice = get('frame-choice');
    choice.hidden = !guess;
    choice.textContent = guess ? 'Your call · ' + guess : '';
    paint();
    get('frame-announcement').textContent = scene.textContent.trim() + ' GP estimate ' +
      get('frame-estimate').textContent + '. Measured IoU ' + get('frame-measure').textContent + '.';
  }

  gallery.forEach(button => button.addEventListener('click', () => selectScene(button)));
  root.querySelectorAll('[data-guess]').forEach(button => button.addEventListener('click', () => {
    reveal(button.dataset.guess);
    split.focus({preventScroll: true});
  }));
  get('frame-reset').addEventListener('click', () => {
    selectScene(activeButton);
    root.querySelector('[data-guess]').focus({preventScroll: true});
  });
  pair.addEventListener('change', paint);
  reference.addEventListener('change', () => {
    if (!pair.value.endsWith('reference')) pair.value = 'prediction-reference';
    paint();
  });
  zoom.addEventListener('change', paint);
  split.addEventListener('input', positionDivider);

  function openLinkedScene() {
    const target = get(location.hash.slice(1));
    if (!target || !root.contains(target)) return;
    let button = gallery.find(item => item === target || get(item.getAttribute('aria-controls')).contains(target));
    if (target === audit || target === get('junction-reference')) button = get('sunny-junction');
    if (!button) return;
    selectScene(button);
    if (target !== button) reveal('');
    if (target === audit) audit.open = true;
    target.scrollIntoView();
  }

  selectScene(activeButton);
  root.hidden = false;
  window.addEventListener('hashchange', openLinkedScene);
  openLinkedScene();
})();
