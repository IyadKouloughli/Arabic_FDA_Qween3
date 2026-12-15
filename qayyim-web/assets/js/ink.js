/* القيم — الحبر الأحمر: تُلوَّن الحركات بالأحمر كما في المخطوطات القديمة.
   يُرسَم النص طبقتين متطابقتين: الحروف بلون الحبر، والحركات وحدها بالأحمر فوقها،
   بخطّين مأخوذين من أميري نفسه، فيبقى وضع الحركات فوق الحروف كما صمّمه الخط. */
(function () {
  'use strict';
  function set(el, s) {
    el.textContent = '';
    el.classList.add('ink-on');
    el.dataset.t = s;
    var b = document.createElement('span'); b.className = 'ink-b'; b.textContent = s;
    var m = document.createElement('span'); m.className = 'ink-m'; m.textContent = s; m.setAttribute('aria-hidden', 'true');
    el.appendChild(b); el.appendChild(m);
  }
  function text(el) { return el.dataset.t != null ? el.dataset.t : el.textContent; }
  window.QY = { set: set, text: text };
  function init() {
    var n = document.querySelectorAll('.ink');
    for (var i = 0; i < n.length; i++) if (!n[i].dataset.t) set(n[i], n[i].textContent);
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
