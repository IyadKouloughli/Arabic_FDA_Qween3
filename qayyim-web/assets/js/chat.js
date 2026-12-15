/* القيم — منطق واجهة المحادثة (بدون مكتبات خارجية) */
(function () {
  'use strict';

  /* ================= الإعدادات والثوابت ================= */
  var CFG = Object.assign({ apiUrl: '', stream: false, headers: {}, timeoutMs: 60000 }, window.QAYYIM_CONFIG || {});
  var KEY = 'qayyim.chats.v1';
  var MODE_KEY = 'qayyim.mode.v1';

  var MODES = {
    tashkeel: { label: 'تشكيل النص', ph: 'اكتب أو الصق النص العربي الذي تريد تشكيله…', tag: 'نص مشكول' },
    hadith:   { label: 'أسئلة الحديث', ph: 'اسأل عن حديث: درجته، سنده، رواته…', tag: 'إجابة في الحديث' }
  };

  /* ================= أدوات صغيرة ================= */
  var $ = function (s) { return document.querySelector(s); };
  function el(tag, cls, txt) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (txt != null) e.textContent = txt;
    return e;
  }
  function sleep(ms, signal) {
    return new Promise(function (res, rej) {
      var t = setTimeout(res, ms);
      if (signal) signal.addEventListener('abort', function () {
        clearTimeout(t);
        rej(new DOMException('Aborted', 'AbortError'));
      }, { once: true });
    });
  }
  var ICONS = {
    copy: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V6a2 2 0 0 1 2-2h9"/></svg>',
    redo: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 11a8 8 0 1 0-2.3 5.7M20 5v6h-6"/></svg>',
    del:  '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/></svg>'
  };
  function iconBtn(icon, label, cls) {
    var b = el('button', cls || '');
    b.type = 'button';
    b.innerHTML = ICONS[icon] + (label ? '<span>' + label + '</span>' : '');
    if (!label) b.setAttribute('aria-label', 'حذف');
    return b;
  }

  /* ================= الحالة ================= */
  var chats = load();
  var currentId = null;
  var savedMode = localStorage.getItem(MODE_KEY);
  var mode = savedMode === 'tashkeel' || savedMode === 'hadith' ? savedMode : 'hadith';
  var busy = false;
  var ctrl = null;       // AbortController للطلب
  var stopFlag = false;  // إيقاف الكتابة التدريجية

  function load() {
    try { var v = JSON.parse(localStorage.getItem(KEY) || '[]'); return Array.isArray(v) ? v : []; }
    catch (e) { return []; }
  }
  function save() {
    try { localStorage.setItem(KEY, JSON.stringify(chats.slice(0, 50))); } catch (e) {}
  }
  function current() { return chats.filter(function (c) { return c.id === currentId; })[0] || null; }

  /* ================= العناصر ================= */
  var shell = $('#shell'), side = $('#side'), feed = $('#feed'), thread = $('#thread'), welcome = $('#welcome');
  var hist = $('#hist'), input = $('#input'), sendBtn = $('#send'), badge = $('#modeBadge');
  var icoSend = $('#icoSend'), icoStop = $('#icoStop');
  var mq = window.matchMedia('(max-width: 900px)');

  /* ================= الوضع (تشكيل / حديث) ================= */
  function setMode(m) {
    mode = m;
    try { localStorage.setItem(MODE_KEY, m); } catch (e) {}
    Array.prototype.forEach.call(document.querySelectorAll('.chip'), function (c) {
      c.setAttribute('aria-pressed', String(c.dataset.mode === m));
    });
    input.placeholder = MODES[m].ph;
    badge.textContent = MODES[m].label;
  }
  Array.prototype.forEach.call(document.querySelectorAll('.chip'), function (c) {
    c.addEventListener('click', function () { setMode(c.dataset.mode); input.focus(); });
  });

  /* ================= الشريط الجانبي ================= */
  function sideIsOpen() {
    return mq.matches ? shell.classList.contains('side-open') : !shell.classList.contains('side-closed');
  }
  function syncMenu() { $('#menuBtn').setAttribute('aria-expanded', String(sideIsOpen())); }
  function toggleSide(force) {
    if (mq.matches) shell.classList.toggle('side-open', force);
    else shell.classList.toggle('side-closed', force === undefined ? undefined : !force);
    syncMenu();
  }
  $('#menuBtn').addEventListener('click', function () { toggleSide(); });
  $('#sideClose').addEventListener('click', function () { toggleSide(false); });
  $('#scrim').addEventListener('click', function () { toggleSide(false); });
  document.addEventListener('keydown', function (e) {
    if (e.key === 'Escape' && mq.matches && shell.classList.contains('side-open')) toggleSide(false);
  });
  (mq.addEventListener ? mq.addEventListener.bind(mq, 'change') : mq.addListener.bind(mq))(function () {
    shell.classList.remove('side-open', 'side-closed');
    syncMenu();
  });
  syncMenu();

  function renderHistory() {
    hist.textContent = '';
    if (!chats.length) { hist.appendChild(el('p', 'empty', 'لا توجد محادثات بعد.')); return; }
    chats.slice().sort(function (a, b) { return b.ts - a.ts; }).forEach(function (c) {
      var row = el('div', 'hi' + (c.id === currentId ? ' on' : ''));
      var t = el('button', 't', c.title || 'محادثة جديدة');
      t.type = 'button';
      t.title = c.title;
      t.addEventListener('click', function () { openChat(c.id); });
      var x = iconBtn('del', '', 'x');
      x.addEventListener('click', function () {
        if (!window.confirm('حذف هذه المحادثة؟')) return;
        chats = chats.filter(function (k) { return k.id !== c.id; });
        save();
        if (currentId === c.id) startNew();
        else renderHistory();
      });
      row.appendChild(t);
      row.appendChild(x);
      hist.appendChild(row);
    });
  }

  function openChat(id) {
    if (busy) stop();
    currentId = id;
    var c = current();
    if (c && c.messages.length) {
      var lastUser = c.messages.filter(function (m) { return m.role === 'user'; }).pop();
      if (lastUser) setMode(lastUser.mode);
    }
    renderHistory();
    renderThread();
    if (mq.matches) toggleSide(false);
  }
  function startNew() {
    if (busy) stop();
    currentId = null;
    renderHistory();
    renderThread();
    input.focus();
    if (mq.matches) toggleSide(false);
  }
  $('#newChat').addEventListener('click', startNew);

  /* ================= عرض الرسائل ================= */
  function tagText(m) { return MODES[m.mode] ? MODES[m.mode].tag : ''; }
  function userNode(m) {
    var a = el('article', 'msg user');
    a.appendChild(el('div', 'bub', m.text));
    return a;
  }
  function botNode(m) {
    var a = el('article', 'msg bot' + (m.error ? ' err' : ''));
    var av = el('div', 'av'); av.setAttribute('aria-hidden', 'true'); av.appendChild(el('i'));
    var body = el('div', 'body');
    if (!m.error) body.appendChild(el('p', 'tag', tagText(m)));
    var txt = el('p', 'txt');
    QY.set(txt, m.text || '');
    txt.setAttribute('dir', 'rtl');
    body.appendChild(txt);
    a.appendChild(av);
    a.appendChild(body);
    a._txt = txt;
    a._body = body;
    return a;
  }
  function addActions(node, m, isLast) {
    var bar = el('div', 'acts');
    var copy = iconBtn('copy', 'نسخ');
    copy.addEventListener('click', function () {
      copyText(m.text).then(function () {
        copy.lastChild.textContent = 'تم النسخ';
        setTimeout(function () { copy.lastChild.textContent = 'نسخ'; }, 1600);
      });
    });
    bar.appendChild(copy);
    if (isLast) {
      var redo = iconBtn('redo', 'إعادة');
      redo.addEventListener('click', regenerate);
      bar.appendChild(redo);
    }
    node._body.appendChild(bar);
  }
  function copyText(s) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      return navigator.clipboard.writeText(s).catch(function () { legacyCopy(s); });
    }
    legacyCopy(s);
    return Promise.resolve();
  }
  function legacyCopy(s) {
    var t = document.createElement('textarea');
    t.value = s; t.style.position = 'fixed'; t.style.opacity = '0';
    document.body.appendChild(t); t.select();
    try { document.execCommand('copy'); } catch (e) {}
    document.body.removeChild(t);
  }
  function scrollEnd() { feed.scrollTo({ top: feed.scrollHeight, behavior: 'auto' }); }

  function renderThread() {
    thread.textContent = '';
    var c = current();
    var has = !!(c && c.messages.length);
    welcome.hidden = has;
    if (has) {
      c.messages.forEach(function (m, i) {
        if (m.role === 'user') thread.appendChild(userNode(m));
        else {
          var n = botNode(m);
          if (!m.stopped || m.text) addActions(n, m, i === c.messages.length - 1);
          thread.appendChild(n);
        }
      });
      scrollEnd();
    }
    updateSend();
  }

  /* ================= الإرسال ================= */
  function updateSend() {
    if (busy) {
      sendBtn.disabled = false;
      sendBtn.setAttribute('aria-label', 'إيقاف');
      icoSend.hidden = true; icoStop.hidden = false;
    } else {
      sendBtn.disabled = !input.value.trim();
      sendBtn.setAttribute('aria-label', 'إرسال');
      icoSend.hidden = false; icoStop.hidden = true;
    }
  }
  function autoGrow() {
    input.style.height = 'auto';
    input.style.height = Math.min(input.scrollHeight, 220) + 'px';
  }
  input.addEventListener('input', function () { autoGrow(); updateSend(); });
  input.addEventListener('keydown', function (e) {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      if (!busy) $('#composer').requestSubmit();
    }
  });
  $('#composer').addEventListener('submit', function (e) {
    e.preventDefault();
    if (busy) { stop(); return; }
    var v = input.value;
    input.value = '';
    autoGrow();
    send(v);
  });

  function stop() {
    stopFlag = true;
    if (ctrl) ctrl.abort();
  }

  function send(text) {
    text = (text || '').trim();
    if (!text || busy) return;
    var c = current();
    if (!c) {
      c = { id: 'c' + Date.now().toString(36) + Math.random().toString(36).slice(2, 6), title: '', ts: Date.now(), messages: [] };
      chats.unshift(c);
      currentId = c.id;
    }
    if (!c.title) c.title = text.length > 40 ? text.slice(0, 40) + '…' : text;
    c.ts = Date.now();
    c.messages.push({ role: 'user', text: text, mode: mode });
    save();
    renderHistory();
    renderThread();
    return respond(c);
  }

  function regenerate() {
    var c = current();
    if (!c || busy) return;
    while (c.messages.length && c.messages[c.messages.length - 1].role !== 'user') c.messages.pop();
    save();
    renderThread();
    respond(c);
  }

  function respond(c) {
    var lastUser = c.messages.filter(function (m) { return m.role === 'user'; }).pop();
    if (!lastUser) return;
    busy = true; stopFlag = false; updateSend();

    var msg = { role: 'bot', text: '', mode: lastUser.mode };
    var node = botNode(msg);
    var dots = el('div', 'dots'); dots.setAttribute('aria-label', 'جارٍ التفكير');
    dots.innerHTML = '<i></i><i></i><i></i>';
    node._body.appendChild(dots);
    thread.appendChild(node);
    scrollEnd();

    ctrl = new AbortController();
    var timeout = CFG.apiUrl ? setTimeout(function () { ctrl.abort(); msg._timeout = true; }, CFG.timeoutMs) : null;

    function showText(t) {
      if (dots.parentNode) dots.parentNode.removeChild(dots);
      QY.set(node._txt, t);
      node._txt.classList.add('typing');
      scrollEnd();
    }

    return ask(lastUser, ctrl.signal, showText, recentHistory(c, lastUser))
      .then(function (answer) { return typeOut(node._txt, answer, showText).then(function () { msg.text = answer; }); })
      .catch(function (err) {
        if (err && err.name === 'AbortError' && !msg._timeout) {
          msg.text = QY.text(node._txt) || '';
          msg.stopped = true;
          if (!msg.text) { msg.text = 'تم إيقاف التوليد.'; msg.error = true; }
        } else {
          msg.error = true;
          msg.text = msg._timeout
            ? 'استغرق الطلب وقتًا طويلًا. حاول مرة أخرى.'
            : err && err.userMessage
              ? err.message
              : 'تعذّر الحصول على الإجابة. تحقّق من الاتصال وحاول مرة أخرى.';
        }
      })
      .then(function () {
        if (timeout) clearTimeout(timeout);
        delete msg._timeout;
        c.messages.push(msg);
        c.ts = Date.now();
        save();
        busy = false; ctrl = null;
        renderHistory();
        if (currentId === c.id) renderThread();
        updateSend();
      });
  }

  function recentHistory(chat, userMsg) {
    var index = chat.messages.indexOf(userMsg);
    if (index < 1) return [];
    var previous = chat.messages.slice(0, index).filter(function (m) {
      return m.mode === 'hadith' && !m.error && m.text;
    });
    var recent = previous.slice(-3);
    var lastHadithAnswer = null;
    for (var i = previous.length - 1; i >= 0; i--) {
      if (previous[i].role === 'bot' && /نص الحديث\s*[:：]/.test(previous[i].text)) {
        lastHadithAnswer = previous[i];
        break;
      }
    }
    if (lastHadithAnswer && recent.indexOf(lastHadithAnswer) < 0) {
      recent.unshift(lastHadithAnswer);
    }
    return recent.slice(0, 4)
      .filter(function (m) {
        return m.mode === 'hadith' && !m.error && m.text;
      })
      .map(function (m) {
        return {
          role: m.role === 'bot' ? 'assistant' : 'user',
          text: m.text
        };
      });
  }

  /* كتابة تدريجية (كلمة بكلمة) ليظهر الرد كما في تطبيقات المحادثة */
  function typeOut(node, full, show) {
    return new Promise(function (resolve) {
      var parts = full.split(/(\s+)/);
      var i = 0, out = '';
      (function tick() {
        if (stopFlag) { node.classList.remove('typing'); return resolve(); }
        if (i >= parts.length) { QY.set(node, full); node.classList.remove('typing'); return resolve(); }
        var n = Math.max(2, Math.ceil(parts.length / 60)); // الردود الطويلة أسرع
        out += parts.slice(i, i + n).join('');
        i += n;
        show(out);
        setTimeout(tick, 38);
      })();
    }).then(function () { if (stopFlag) throw new DOMException('Aborted', 'AbortError'); });
  }

  /* ================= الاتصال بالنموذج ================= */
  function ask(userMsg, signal, onPartial, history) {
    var payload = { mode: userMsg.mode, text: userMsg.text };
    if (userMsg.mode === 'hadith' && history && history.length) payload.history = history;
    if (!CFG.apiUrl) return sleep(750, signal).then(function () { return demo(payload); });

    return fetch(CFG.apiUrl, {
      method: 'POST',
      headers: Object.assign({ 'Content-Type': 'application/json' }, CFG.headers),
      body: JSON.stringify(payload),
      signal: signal
    }).then(function (res) {
      if (!res.ok) {
        return res.json().catch(function () { return {}; }).then(function (data) {
          var error = new Error(data.error || 'تعذر تنفيذ الطلب.');
          error.userMessage = true;
          throw error;
        });
      }
      if (CFG.stream && res.body && res.body.getReader) {
        var reader = res.body.getReader(), dec = new TextDecoder('utf-8'), acc = '';
        return (function pump() {
          return reader.read().then(function (r) {
            if (r.done) return acc;
            acc += dec.decode(r.value, { stream: true });
            onPartial(acc);
            return pump();
          });
        })().then(function (t) { return { streamed: true, text: t }; });
      }
      return res.json().then(function (d) { return { streamed: false, text: String(d.answer != null ? d.answer : (d.text || '')) }; });
    }).then(function (r) {
      var t = r.text || '';
      if (!t.trim()) throw new Error('empty');
      return t;
    });
  }

  /* ---------- وضع العرض التجريبي (بدون خادم) ---------- */
  function norm(s) {
    return s.replace(/[ً-ْٰـ]/g, '')
      .replace(/[إأآٱ]/g, 'ا').replace(/ى/g, 'ي').replace(/ة/g, 'ه')
      .replace(/[«»"“”'؟?!.,،؛:()\[\]]/g, ' ').replace(/\s+/g, ' ').trim();
  }
  var DEMO_TASHKEEL = {};
  DEMO_TASHKEEL[norm('إن الله لا ينظر إلى صوركم وأموالكم ولكن ينظر إلى قلوبكم وأعمالكم')] =
    'إِنَّ اللهَ لَا يَنْظُرُ إِلَى صُوَرِكُمْ وَأَمْوَالِكُمْ وَلَكِنْ يَنْظُرُ إِلَى قُلُوبِكُمْ وَأَعْمَالِكُمْ';
  DEMO_TASHKEEL[norm('ذهب الولد إلى المدرسة')] = 'ذَهَبَ الوَلَدُ إِلَى المَدْرَسَةِ';

  var DEMO_HADITH_KEY = norm('إنما الأعمال بالنيات');
  var DEMO_HADITH = {
    grade: 'حَدِيثٌ صَحِيحٌ، مُتَّفَقٌ عَلَيْهِ؛ رَوَاهُ البُخَارِيُّ وَمُسْلِمٌ مِنْ حَدِيثِ عُمَرَ بْنِ الخَطَّابِ رَضِيَ اللهُ عَنْهُ.',
    sanad: 'يَرْوِيهِ يَحْيَى بْنُ سَعِيدٍ الأَنْصَارِيُّ، عَنْ مُحَمَّدِ بْنِ إِبْرَاهِيمَ التَّيْمِيِّ، عَنْ عَلْقَمَةَ بْنِ وَقَّاصٍ اللَّيْثِيِّ، عَنْ عُمَرَ بْنِ الخَطَّابِ رَضِيَ اللهُ عَنْهُ.',
    rawi: 'رَاوِيهِ مِنَ الصَّحَابَةِ: عُمَرُ بْنُ الخَطَّابِ رَضِيَ اللهُ عَنْهُ.'
  };
  var DEMO_FALLBACK = 'هذا وضع العرض التجريبي، ولم يُربط النموذج بعد، فلا أستطيع معالجة هذا الطلب. اضبط apiUrl في الملف assets/js/config.js لتصل الطلبات إلى النموذج الفعلي.';

  function demo(p) {
    var n = norm(p.text);
    if (p.mode === 'tashkeel') return DEMO_TASHKEEL[n] || DEMO_FALLBACK;
    if (n.indexOf(DEMO_HADITH_KEY) < 0) return DEMO_FALLBACK;
    var t = /(سند|اسناد)/.test(n) ? 'sanad' : /(راوي|رواه|رواة)/.test(n) ? 'rawi' : 'grade';
    return DEMO_HADITH[t];
  }

  /* ================= بطاقات الاقتراحات ================= */
  Array.prototype.forEach.call(document.querySelectorAll('#sug button'), function (b) {
    b.addEventListener('click', function () {
      setMode(b.dataset.mode);
      send(b.dataset.text);
    });
  });

  /* ================= البدء ================= */
  setMode(mode);
  renderHistory();
  renderThread();
  autoGrow();
  updateSend();
  if (!mq.matches) input.focus();
})();
