/* Study tools for the Coding Agent RL note. Loaded only on this page. */
(function () {
  'use strict';

  const article = document.getElementById('post-content');
  const find = (selector, parent = article) => parent.querySelector(selector);
  const all = (selector, parent = article) => Array.from(parent.querySelectorAll(selector));
  const twoDigits = n => String(n).padStart(2, '0');
  const clock = t => twoDigits(Math.floor(t / 60)) + ':' + twoDigits(Math.floor(t % 60));
  function seconds(time) {
    const [minutes, rest] = time.split(':').map(Number);
    return minutes * 60 + rest;
  }
  const fixed = (number, places = 4) =>
    (Math.abs(number) < 1e-10 ? 0 : number).toFixed(places).replace('-', '−');

  const key = 'coding-agent-rl-v1';
  const state = { done: [], answers: {}, time: 0, speed: 1 };
  try {
    const stored = JSON.parse(localStorage.getItem(key));
    if (Array.isArray(stored?.done)) state.done = stored.done;
    if (stored?.answers && typeof stored.answers === 'object') state.answers = stored.answers;
    if (Number.isFinite(stored?.time)) state.time = stored.time;
    if (Number.isFinite(stored?.speed)) state.speed = stored.speed;
  } catch { /* Storage is optional. */ }

  function save() {
    try {
      localStorage.setItem(key, JSON.stringify(state));
    } catch { /* Keep working in memory in private browsing. */ }
  }

  const lessons = all('h2[data-start]').map(heading => ({
    heading,
    title: heading.textContent,
    start: seconds(heading.dataset.start)
  }));

  function setUpLessons() {
    const jump = find('#rl-jump');
    const progress = find('.rl-progress');
    const quiz = find('#c12');

    function updateProgress() {
      let completed = 0;
      lessons.forEach(({ heading, button }) => {
        const done = state.done.includes(heading.id);
        if (done) completed++;
        button.textContent = done ? '✓ Completed' : 'Mark complete';
        button.setAttribute('aria-pressed', String(done));
        document.querySelector('#toc a[href="#' + heading.id + '"]')?.classList.toggle('rl-done', done);
      });
      find('progress', progress).value = completed;
      find('span', progress).textContent = completed + ' of ' + lessons.length + ' complete';
    }

    all('h2[data-start], h3[data-start]').forEach(heading => {
      const row = document.createElement('div');
      row.className = 'rl-heading';
      const cue = document.createElement('button');
      cue.type = 'button';
      cue.className = 'rl-cue';
      cue.dataset.start = heading.dataset.start;
      cue.textContent = cue.dataset.start;
      heading.before(row);
      row.append(heading, cue);
    });

    lessons.forEach((lesson, index) => {
      const { heading, title } = lesson;
      jump.add(new Option(title, heading.id));
      const end = document.createElement('div');
      end.className = 'rl-row rl-end';
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'chip';
      lesson.button = button;
      button.addEventListener('click', () => {
        state.done = state.done.includes(heading.id)
          ? state.done.filter(id => id !== heading.id)
          : state.done.concat(heading.id);
        updateProgress();
        save();
      });
      const next = document.createElement('a');
      const target = lessons[index + 1]?.heading || quiz;
      next.href = '#' + target.id;
      next.textContent = target.textContent.replace(/^\d+\. /, '') + ' →';
      end.append(button, next);
      (target.closest('.rl-heading') || target).before(end);
    });

    jump.add(new Option(quiz.textContent, quiz.id));
    jump.hidden = progress.hidden = false;
    jump.addEventListener('change', () => {
      if (jump.value) location.hash = jump.value;
      jump.selectedIndex = 0;
    });
    updateProgress();
    // The shared script builds the table of contents after this script runs.
    document.addEventListener('DOMContentLoaded', updateProgress);
    const print = find('#rl-print');
    print.hidden = false;
    print.addEventListener('click', () => window.print());
    let folded = [];
    window.addEventListener('beforeprint', () => {
      folded = all('details:not([open])');
      folded.forEach(section => { section.open = true; });
    });
    window.addEventListener('afterprint', () => {
      folded.forEach(section => { section.open = false; });
    });
  }

  function setUpMask() {
    const buttons = all('#rl-mask button');
    const notes = [
      'A through D form the initial prompt. They condition the first action and carry no policy loss.',
      'The model generated E through G. The next prompt keeps them intact, so they count once in the merged segment.',
      find('#rl-mask p').textContent,
      'J through L are new model actions after the tool result. Score each token against the prefix it actually saw.'
    ];
    buttons.forEach((button, index) => {
      button.addEventListener('click', () => {
        buttons.forEach(item => item.setAttribute('aria-pressed', String(item === button)));
        find('#rl-mask p').textContent = notes[index];
      });
    });
  }

  function setUpAdvantages() {
    const lab = find('#rl-advantages');
    const runs = all('tr[data-run]', lab).map(row => ({
      row, id: row.dataset.run, button: find('button', row), select: find('select', row)
    }));

    function calculate() {
      const count = runs.reduce((sum, run) => sum + run.size, 0);
      const total = runs.filter(run => run.pass).length;
      const mean = total / count;
      // A run contributes K copies of R / K to the population statistics.
      const rewards = runs.map(run => Number(run.pass) / run.size);
      const variance = rewards.reduce((sum, r, i) => sum + runs[i].size * (r - mean) ** 2, 0) / count;
      const std = Math.sqrt(variance);
      const advantages = rewards.map(r => (r - mean) / (std + 1e-6));
      const scale = Math.max(1, ...advantages.map(Math.abs));
      const negative = [];

      runs.forEach(({ row, id, button, select, pass, size }, i) => {
        const a = advantages[i];
        button.textContent = pass ? 'Pass' : id === 'F' ? 'Timeout' : 'Fail';
        button.setAttribute('aria-pressed', String(pass));
        select.value = size;
        find('.rl-reward', row).textContent = fixed(rewards[i], 3);
        find('.rl-adv', row).textContent = (a > 0 ? '+' : '') + fixed(a);
        row.classList.toggle('rl-pass', a > 0);
        row.classList.toggle('rl-fail', a < 0);
        const bar = find('i', row);
        bar.style.width = Math.abs(a) / scale * 50 + '%';
        bar.style.left = 50 + Math.min(0, a) / scale * 50 + '%';
        if (pass && a < 0) negative.push(id);
      });

      find('#rl-count').textContent = count;
      find('#rl-sum').textContent = total;
      find('#rl-mean').textContent = fixed(mean);
      find('#rl-std').textContent = fixed(std);
      let explanation = 'The mean segment reward is ' + total + ' / ' + count + ' ≈ ' + fixed(mean) +
        '. Segments above the mean have positive advantage. Those below it have negative advantage.';
      if (std === 0) {
        explanation = 'All segments have the same reward. Subtracting the mean gives zero advantage everywhere.';
      } else if (negative.length) {
        explanation = 'Negative advantage despite passing (' + negative.join(', ') +
          '). Each segment earns less than the mean of ' + fixed(mean) + ' after splitting the reward.';
      }
      find('.rl-explanation', lab).textContent = explanation;
    }

    function preset(name) {
      runs.forEach((run, i) => {
        run.pass = name === 'negative' || (name !== 'fail' && i % 2 === 0);
        run.size = i % 2 === 0 ? 3 : 2;
        if (name === 'single') run.size = 1;
        if (name === 'negative') run.size = i === 0 ? 4 : 1;
      });
      calculate();
    }

    runs.forEach(run => {
      run.button.addEventListener('click', () => { run.pass = !run.pass; calculate(); });
      run.select.addEventListener('change', () => { run.size = Number(run.select.value); calculate(); });
    });
    all('[data-preset]', lab).forEach(button => {
      button.addEventListener('click', () => preset(button.dataset.preset));
    });
    preset('lecture');
    lab.hidden = false;
  }

  function setUpClipping() {
    const lab = find('#rl-clipping');
    const ratio = find('#rl-ratio');
    const masked = find('#rl-tool');
    const signs = all('[data-adv]', lab);
    let advantage = 0.815;

    function draw() {
      const r = Number(ratio.value);
      const a = masked.checked ? 0 : advantage;
      const raw = t => -t * a;
      const loss = t => -Math.min(t * a, Math.max(0.8, Math.min(t, 1.2)) * a);
      const x = t => 46 + (t - 0.4) / 1.2 * 414;
      const y = v => advantage > 0 ? 22 - v / 1.4 * 147 : 169 - v / 2.1 * 147;
      const ticks = advantage > 0 ? [0, -0.4, -0.8, -1.2] : [0, 0.5, 1, 1.5, 2];
      const path = fn => [0.4, 0.8, 1.2, 1.6].map(t => x(t) + ',' + y(fn(t))).join(' ');
      let svg = `<rect x="${x(0.8)}" y="15" width="${x(1.2) - x(0.8)}" height="154" fill="var(--accent-wash)"/>`;
      for (const tick of ticks) {
        svg += `<path d="M46 ${y(tick)}H460" stroke="var(--line)"/>
          <text x="37" y="${y(tick) + 4}" text-anchor="end">${tick}</text>`;
      }
      for (const tick of [0.4, 0.6, 0.8, 1, 1.2, 1.4, 1.6]) {
        if (tick === 0.8 || tick === 1.2) {
          svg += `<path d="M${x(tick)} 15V169" stroke="var(--line-strong)" stroke-dasharray="4 4"/>`;
        }
        svg += `<text x="${x(tick)}" y="190" text-anchor="middle">${tick.toFixed(1)}</text>`;
      }
      find('#rl-curve').innerHTML = svg + `
        <text x="10" y="14">ℓ</text><text x="487" y="190">ρ</text>
        <polyline points="${path(raw)}" fill="none" stroke="var(--muted)" stroke-width="2" stroke-dasharray="5 4"/>
        <polyline points="${path(loss)}" fill="none" stroke="var(--accent-ink)" stroke-width="3"/>
        <path d="M${x(r)} 15V169" stroke="var(--muted)" stroke-dasharray="2 3"/>
        <circle cx="${x(r)}" cy="${y(loss(r))}" r="5" fill="var(--accent-ink)" stroke="var(--surface)" stroke-width="2"/>`;
      find('output', lab).value = fixed(r, 3);
      signs.forEach(b => b.setAttribute('aria-pressed', String(Number(b.dataset.adv) === advantage)));
      let reason = 'Both branches agree inside the clipping interval.';
      if (loss(r) > raw(r)) {
        reason = 'Clipping is active. The loss stays flat in this region.';
      } else if (r < 0.8 || r > 1.2) {
        reason = 'The ratio is outside the interval, but the smaller objective still comes from the unclipped branch.';
      }
      find('.rl-explanation', lab).textContent = masked.checked
        ? 'The tool supplied this token. Its mask is 0, so its policy loss is zero at every ratio.'
        : 'ℓ = ' + fixed(loss(r)) + ' (unclipped ' + fixed(raw(r)) + '). ' + reason;
    }

    signs.forEach(button => button.addEventListener('click', () => {
      advantage = Number(button.dataset.adv);
      draw();
    }));
    masked.addEventListener('change', draw);
    ratio.addEventListener('input', draw);
    find('#rl-reset-clip').addEventListener('click', () => {
      advantage = 0.815;
      masked.checked = false;
      ratio.value = ratio.defaultValue;
      draw();
    });
    draw();
    lab.hidden = false;
  }

  function setUpQuiz() {
    const quiz = find('#rl-quiz');
    const questions = all('fieldset', quiz);
    find('.rl-row', quiz).hidden = false;

    function update() {
      let answered = 0;
      let correct = 0;
      questions.forEach((question, i) => {
        const choice = state.answers[i];
        const right = choice === question.dataset.answer;
        if (choice) answered++;
        if (right) correct++;
        all('input', question).forEach(input => {
          input.checked = input.value === choice;
          input.parentElement.classList.toggle('rl-correct', Boolean(choice) && input.value === question.dataset.answer);
          input.parentElement.classList.toggle('rl-incorrect', input.checked && !right);
        });
        const explanation = find('details', question);
        explanation.hidden = !choice;
        explanation.open = Boolean(choice);
        find('summary', question).textContent = right ? 'Correct' : 'Try again';
      });
      const count = questions.length;
      find('#rl-score').textContent = answered + ' of ' + count + ' answered · ' + correct + ' correct';
      find('#rl-result').textContent = answered < count ? '' : correct === count
        ? 'All correct. Can you explain why 20 samples produce only eight trajectory losses without using a formula?'
        : correct + ' of ' + count + ' correct. Revisit the linked lessons and try another answer.';
    }

    questions.forEach((question, i) => {
      question.addEventListener('change', event => {
        state.answers[i] = event.target.value;
        update();
        save();
      });
    });
    find('#rl-retry').addEventListener('click', () => {
      state.answers = {};
      update();
      save();
      find('#c12').scrollIntoView();
    });
    update();
  }

  function setUpPlayer() {
    const audio = find('#rl-audio');
    const seek = find('#rl-seek');
    const speed = find('#rl-speed');
    const toggle = find('#rl-play');
    const follow = find('#rl-follow');
    const error = find('#rl-error');
    const duration = Number(seek.max);
    let position = state.time > 0 && state.time < duration - 0.25 ? state.time : 0;
    let current = lessons[0];
    let dragging = false;

    function showPosition(time) {
      const label = clock(time >= duration - 0.1 ? Math.round(duration) : time);
      seek.value = time;
      seek.setAttribute('aria-valuetext', label);
      find('#rl-elapsed').textContent = label;
      current = lessons.filter(lesson => lesson.start <= time).pop() || lessons[0];
      find('span', follow).textContent = current.title;
      follow.dataset.lesson = 'Lesson ' + current.title.split('.')[0];
      follow.setAttribute('aria-label', 'Go to ' + current.title);
    }

    function remember() {
      state.time = audio.ended ? 0 : position;
      save();
    }

    function go(time) {
      position = Math.max(0, Math.min(duration, time));
      // Do not request the recording merely to restore a saved position.
      if (audio.readyState >= 1) audio.currentTime = position;
      showPosition(position);
      remember();
    }

    function play() {
      error.hidden = true;
      audio.play().catch(e => {
        if (e.name !== 'AbortError') error.hidden = false;
      });
    }

    function listen(time) {
      go(time);
      play();
    }

    function playback() {
      toggle.setAttribute('aria-label', audio.paused ? 'Play' : 'Pause');
      toggle.classList.toggle('is-playing', !audio.paused);
    }

    speed.value = String(state.speed);
    if (!speed.value) speed.value = '1';
    audio.defaultPlaybackRate = audio.playbackRate = Number(speed.value);
    speed.addEventListener('change', () => {
      state.speed = Number(speed.value);
      audio.defaultPlaybackRate = audio.playbackRate = state.speed;
      save();
    });
    audio.addEventListener('loadedmetadata', () => { audio.currentTime = position; });
    audio.addEventListener('play', playback);
    audio.addEventListener('pause', () => { playback(); remember(); });
    audio.addEventListener('ended', () => { playback(); remember(); });
    audio.addEventListener('timeupdate', () => {
      if (dragging || audio.readyState < 1) return;
      position = audio.currentTime;
      showPosition(position);
      if (Math.abs(state.time - position) > 4) remember();
    });
    audio.addEventListener('error', () => { error.hidden = false; });
    window.addEventListener('pagehide', remember);
    toggle.addEventListener('click', () => audio.paused ? play() : audio.pause());
    follow.addEventListener('click', () => current.heading.scrollIntoView());
    seek.addEventListener('input', () => {
      dragging = true;
      showPosition(Number(seek.value));
    });
    seek.addEventListener('change', () => { dragging = false; go(Number(seek.value)); });
    seek.addEventListener('pointercancel', () => { dragging = false; showPosition(position); });
    all('[data-skip]').forEach(button => {
      button.addEventListener('click', () => go(position + Number(button.dataset.skip)));
    });
    all('.rl-cue').forEach(button => {
      button.setAttribute('aria-label', 'Listen from ' + button.dataset.start);
      button.addEventListener('click', () => listen(seconds(button.dataset.start)));
    });
    showPosition(position);
    find('.rl-player').hidden = false;
    audio.controls = false;
    document.body.classList.add('rl-playing-enabled');

    // Keep the slide links useful without JavaScript and fetch only the open slide.
    const slides = all('.rl-slides a');
    const gallery = find('#rl-gallery');
    const zoom = find('.rl-image button');
    const image = find('img', zoom);
    const earlier = find('#rl-earlier');
    const later = find('#rl-later');
    const hear = find('#rl-hear');
    let index = 0;

    function showSlide(i) {
      index = Math.max(0, Math.min(slides.length - 1, i));
      const slide = slides[index];
      const time = slide.dataset.time;
      const title = find('span', slide).textContent;
      find('#rl-frame').textContent = 'Slide ' + (index + 1) + ' / ' + slides.length + ' · ' + time;
      find('#rl-caption').textContent = title;
      zoom.setAttribute('aria-pressed', 'false');
      image.src = slide.href;
      image.alt = title + ' (Mandarin lecture slide)';
      earlier.disabled = index === 0;
      later.disabled = index === slides.length - 1;
      hear.textContent = 'Play ' + time;
      if (!gallery.open) gallery.showModal();
    }

    slides.forEach((slide, i) => {
      slide.setAttribute('aria-haspopup', 'dialog');
      slide.addEventListener('click', event => {
        if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        showSlide(i);
      });
    });
    find('#rl-show-slides').addEventListener('click', () => {
      const n = slides.filter(slide => seconds(slide.dataset.time) <= position).length;
      showSlide(n - 1);
    });
    earlier.addEventListener('click', () => showSlide(index - 1));
    later.addEventListener('click', () => showSlide(index + 1));
    hear.addEventListener('click', () => {
      gallery.close();
      listen(seconds(slides[index].dataset.time));
    });
    zoom.addEventListener('click', () => {
      zoom.setAttribute('aria-pressed', String(zoom.getAttribute('aria-pressed') !== 'true'));
    });
    find('#rl-close').addEventListener('click', () => gallery.close());
    gallery.addEventListener('keydown', event => {
      if (event.key === 'ArrowLeft') showSlide(index - 1);
      if (event.key === 'ArrowRight') showSlide(index + 1);
    });
    gallery.addEventListener('click', event => {
      if (event.target === gallery) gallery.close();
    });
  }

  setUpLessons();
  setUpMask();
  setUpAdvantages();
  setUpClipping();
  setUpQuiz();
  setUpPlayer();
}());
