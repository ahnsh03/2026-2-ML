'use strict';

function setupTabs(picker) {
  const tabs = [...picker.querySelectorAll('a')];
  const panels = tabs.map(tab => document.getElementById(tab.hash.slice(1)));

  function select(tab) {
    tabs.forEach((item, index) => {
      const active = item === tab;
      item.setAttribute('aria-selected', String(active));
      item.tabIndex = active ? 0 : -1;
      panels[index].hidden = !active;
    });
  }

  function selectFromHash() {
    const target = document.getElementById(location.hash.slice(1));
    const index = panels.findIndex(panel => panel.contains(target));
    if (index >= 0) {
      const revealTarget = panels[index].hidden && picker.hasAttribute('data-reveal-panel');
      select(tabs[index]);
      if (revealTarget) target.scrollIntoView({behavior: 'instant', block: 'start'});
    } else if (!target || target.id === picker.dataset.tabs) select(tabs[0]);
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
      if (picker.hasAttribute('data-reveal-panel') &&
          panel.getBoundingClientRect().top < picker.getBoundingClientRect().bottom) {
        panel.scrollIntoView({behavior: 'instant', block: 'start'});
      }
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
document.querySelectorAll('[data-tabs]').forEach(setupTabs);
