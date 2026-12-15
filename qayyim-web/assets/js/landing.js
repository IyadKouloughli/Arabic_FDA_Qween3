/* القيم — الصفحة الرئيسية: عرض التشكيل المباشر في العنوان */
(function () {
  'use strict';

  var words = Array.prototype.slice.call(document.querySelectorAll('#hl .w'));
  var sw = document.getElementById('sw');
  var swPlain = document.getElementById('swPlain');
  var swVocal = document.getElementById('swVocal');
  var vocal = true;
  var timer;

  // يحذف الحركات (الفتحة .. السكون + الألف الخنجرية)
  function strip(s) { return s.replace(/[ً-ْٰ]/g, ''); }

  words.forEach(function (w) { w.dataset.v = w.textContent; });

  function render(animate) {
    words.forEach(function (w) {
      QY.set(w, vocal ? w.dataset.v : strip(w.dataset.v));
      if (animate) {
        w.classList.remove('hk-in');
        void w.offsetWidth; // إعادة تشغيل الحركة
        if (vocal) w.classList.add('hk-in');
      }
    });
    sw.classList.toggle('on', vocal);
    sw.setAttribute('aria-pressed', String(vocal));
    swPlain.className = vocal ? '' : 'act';
    swVocal.className = vocal ? 'act' : '';
  }

  sw.addEventListener('click', function () {
    clearTimeout(timer);
    vocal = !vocal;
    render(true);
  });

  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (!reduce) {
    // يبدأ بلا تشكيل ثم يُشكَّل تلقائيًا ليُظهر وظيفة النموذج
    vocal = false;
    render(true);
    timer = setTimeout(function () { vocal = true; render(true); }, 1600);
  } else {
    render(false);
  }

  // إبراز رابط القسم الحالي في الشريط العلوي
  var links = Array.prototype.slice.call(document.querySelectorAll('.pill a'));
  var map = links.map(function (a) { return document.querySelector(a.getAttribute('href')); });
  if ('IntersectionObserver' in window) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        if (!en.isIntersecting) return;
        var i = map.indexOf(en.target);
        if (i < 0) return;
        links.forEach(function (a, j) { a.classList.toggle('on', i === j); });
      });
    }, { rootMargin: '-40% 0px -55% 0px' });
    map.forEach(function (n) { if (n) io.observe(n); });
  }
})();


/* ===== شريط علوي ثابت: يكتسب خلفية عند التمرير ===== */
(function () {
  'use strict';
  var bar = document.querySelector('.top');
  if (!bar) return;
  function onScroll() { bar.classList.toggle('stuck', window.scrollY > 12); }
  window.addEventListener('scroll', onScroll, { passive: true });
  onScroll();
})();

/* ===== عرض محادثة حيّ: يُكتب السؤال ثم تُولَّد الإجابة المشكولة ===== */
(function () {
  'use strict';
  var demo = document.getElementById('demo');
  if (!demo) return;
  var $ = function (id) { return document.getElementById(id); };
  var el = {
    mode: $('dmMode'), user: $('dmUser'), userTxt: $('dmUserTxt'), bot: $('dmBot'), tag: $('dmTag'),
    txt: $('dmBotTxt'), load: $('dmLoad'), input: $('dmInput'), type: $('dmType'), send: $('dmSend'),
    chipT: $('dmChipT'), chipH: $('dmChipH')
  };
  var tabs = Array.prototype.slice.call(document.querySelectorAll('.dm-tab'));

  var S = [
    { mode: 'tashkeel', tag: 'نص مشكول',
      q: 'ذهب الولد إلى المدرسة',
      a: 'ذَهَبَ الوَلَدُ إِلَى المَدْرَسَةِ' },
    { mode: 'hadith', tag: 'إجابة في الحديث',
      q: 'ما درجة حديث «إنما الأعمال بالنيات»؟',
      a: 'حَدِيثٌ صَحِيحٌ، مُتَّفَقٌ عَلَيْهِ؛ رَوَاهُ البُخَارِيُّ وَمُسْلِمٌ مِنْ حَدِيثِ عُمَرَ بْنِ الخَطَّابِ رَضِيَ اللهُ عَنْهُ.' },
    { mode: 'hadith', tag: 'إجابة في الحديث',
      q: 'ما سند حديث «إنما الأعمال بالنيات»؟',
      a: 'يَرْوِيهِ يَحْيَى بْنُ سَعِيدٍ الأَنْصَارِيُّ، عَنْ مُحَمَّدِ بْنِ إِبْرَاهِيمَ التَّيْمِيِّ، عَنْ عَلْقَمَةَ بْنِ وَقَّاصٍ اللَّيْثِيِّ، عَنْ عُمَرَ بْنِ الخَطَّابِ رَضِيَ اللهُ عَنْهُ.' }
  ];

  var run = 0, offscreen = false, auto = true;
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // ينتظر ms ثم يُرجع true؛ يُرجع false إذا بدأ تشغيل جديد. يتوقف مؤقتًا خارج الشاشة أو في تبويب مخفي.
  function wait(ms, id) {
    return new Promise(function (res) {
      (function tick() {
        if (id !== run) return res(false);
        if (offscreen || document.hidden) return void setTimeout(tick, 250);
        setTimeout(function () { res(id === run); }, ms);
      })();
    });
  }
  function setTab(i) { tabs.forEach(function (t, j) { t.setAttribute('aria-pressed', String(i === j)); }); }
  function setMode(m) {
    el.mode.textContent = m === 'tashkeel' ? 'تشكيل النص' : 'أسئلة الحديث';
    el.chipT.classList.toggle('on', m === 'tashkeel');
    el.chipH.classList.toggle('on', m === 'hadith');
  }
  function typed(t) {
    el.type.textContent = t;
    el.input.classList.toggle('empty', !t);
    el.send.classList.toggle('idle', !t);
  }
  function showFinal(i) {
    var s = S[i];
    setTab(i); setMode(s.mode); typed('');
    el.user.hidden = false; el.userTxt.textContent = s.q;
    el.bot.hidden = false; el.load.hidden = true;
    el.tag.textContent = s.tag; QY.set(el.txt, s.a); el.txt.classList.remove('typing');
  }

  async function play(i) {
    var id = ++run, s = S[i];
    setTab(i); setMode(s.mode); typed('');
    el.user.hidden = true; el.bot.hidden = true; el.load.hidden = true;
    el.txt.textContent = ''; el.txt.classList.remove('typing');
    if (!await wait(500, id)) return;

    for (var k = 1; k <= s.q.length; k++) {            // يُكتب السؤال حرفًا حرفًا
      typed(s.q.slice(0, k));
      if (!await wait(46, id)) return;
    }
    if (!await wait(450, id)) return;

    typed('');                                          // إرسال
    el.user.hidden = false; el.userTxt.textContent = s.q;
    el.bot.hidden = false; el.tag.textContent = ''; el.load.hidden = false;
    if (!await wait(900, id)) return;

    el.load.hidden = true; el.tag.textContent = s.tag; el.txt.classList.add('typing');
    var parts = s.a.split(/(\s+)/), out = '';           // تُولَّد الإجابة كلمة كلمة
    for (var j = 0; j < parts.length; j += 2) {
      out += parts.slice(j, j + 2).join('');
      QY.set(el.txt, out);
      if (!await wait(105, id)) return;
    }
    el.txt.classList.remove('typing');
    if (!await wait(4200, id)) return;
    if (auto) play((i + 1) % S.length);
  }

  tabs.forEach(function (t) {
    t.addEventListener('click', function () {
      var i = +t.dataset.i;
      auto = false;                                     // بعد اختيار المستخدم لا ننتقل تلقائيًا
      if (reduce) { run++; showFinal(i); } else { play(i); }
    });
  });

  if (reduce) { showFinal(0); return; }
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(function (es) { offscreen = !es[0].isIntersecting; }, { threshold: 0.15 }).observe(demo);
  }
  play(0);
})();
