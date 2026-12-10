(() => {
  const gallery = document.getElementById('prediction-gallery');
  const buttons = [...gallery.querySelectorAll('.frame-gallery button')];
  const photo = gallery.querySelector('.inspector-photo');
  const divider = photo.querySelector('input');
  const pair = gallery.querySelector('select');
  const layers = {baseline: 'Baseline (B0)', retrained: 'CURVE retrained', reference: 'Ground truth'};
  let current = buttons[0];

  function moveDivider() {
    photo.style.setProperty('--cut', divider.value + '%');
    const [left, right] = pair.value.split('/');
    divider.setAttribute('aria-valuetext', `${divider.value}% ${layers[left]}, ${100 - divider.value}% ${layers[right]}`);
  }

  function showPair() {
    const thumb = current.querySelector('img');
    const [left, right] = pair.value.split('/');
    for (const [side, layer] of [['left', left], ['right', right]]) {
      const img = photo.querySelector(`[data-image="${side}"]`);
      img.src = new URL(layer + '.webp', thumb.src).href;
      img.alt = `${current.textContent.trim()} · ${layers[layer]}`;
      photo.querySelector(`[data-tag="${side}"]`).textContent = layers[layer];
    }
    moveDivider();
  }

  function selectScene(button) {
    current = button;
    for (const item of buttons) {
      const active = item === button;
      item.setAttribute('aria-pressed', String(active));
      document.getElementById(item.getAttribute('aria-controls')).hidden = !active;
    }
    divider.value = divider.defaultValue;
    pair.selectedIndex = 0;
    showPair();
  }

  for (const button of buttons) button.addEventListener('click', () => selectScene(button));
  divider.addEventListener('input', moveDivider);
  pair.addEventListener('change', showPair);
  selectScene(current);
  gallery.hidden = false;
})();
