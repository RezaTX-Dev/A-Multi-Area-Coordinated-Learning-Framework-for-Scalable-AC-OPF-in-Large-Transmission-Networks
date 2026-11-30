(() => {
  'use strict';
  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

  // Keep the generated illustration when available, but degrade to local vector art for a portable Pages bundle.
  $$('img[data-fallback]').forEach((image) => {
    image.addEventListener('error', () => {
      if (image.dataset.fallback && image.src !== new URL(image.dataset.fallback, location.href).href) {
        image.src = image.dataset.fallback;
        image.dataset.fallback = '';
      }
    }, { once: true });
  });

  const menuToggle = $('#menuToggle');
  const primaryNav = $('#primaryNav');
  if (menuToggle && primaryNav) {
    menuToggle.addEventListener('click', () => {
      const open = menuToggle.getAttribute('aria-expanded') !== 'true';
      menuToggle.setAttribute('aria-expanded', String(open));
      primaryNav.classList.toggle('is-open', open);
      const label = menuToggle.querySelector('.sr-only');
      if (label) label.textContent = open ? 'Close navigation' : 'Open navigation';
    });
    $$('a', primaryNav).forEach((link) => link.addEventListener('click', () => {
      primaryNav.classList.remove('is-open');
      menuToggle.setAttribute('aria-expanded', 'false');
      const label = menuToggle.querySelector('.sr-only');
      if (label) label.textContent = 'Open navigation';
    }));
  }

  const progress = $('#readingProgress');
  let ticking = false;
  const updateProgress = () => {
    const max = document.documentElement.scrollHeight - window.innerHeight;
    if (progress) progress.style.width = `${max > 0 ? Math.min(100, window.scrollY / max * 100) : 0}%`;
    ticking = false;
  };
  window.addEventListener('scroll', () => {
    if (!ticking) { window.requestAnimationFrame(updateProgress); ticking = true; }
  }, { passive: true });
  updateProgress();

  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const revealItems = $$('.reveal');
  if ('IntersectionObserver' in window && !reduceMotion.matches) {
    const observer = new IntersectionObserver((entries, currentObserver) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add('is-visible');
          currentObserver.unobserve(entry.target);
        }
      });
    }, { threshold: 0.12, rootMargin: '0px 0px -25px 0px' });
    revealItems.forEach((item) => observer.observe(item));
  } else {
    revealItems.forEach((item) => item.classList.add('is-visible'));
  }

  const motionToggle = $('#motionToggle');
  if (motionToggle) {
    const buttonLabel = $('span:last-child', motionToggle);
    motionToggle.addEventListener('click', () => {
      const paused = document.body.classList.toggle('motion-off');
      motionToggle.setAttribute('aria-pressed', String(paused));
      if (buttonLabel) buttonLabel.textContent = paused ? 'Resume motion' : 'Pause motion';
      const icon = $('.motion-icon', motionToggle);
      if (icon) icon.textContent = paused ? '▶' : 'Ⅱ';
      const svg = $('#networkSvg');
      if (svg && typeof svg.pauseAnimations === 'function') {
        if (paused) svg.pauseAnimations(); else svg.unpauseAnimations();
      }
    });
    if (reduceMotion.matches) {
      document.body.classList.add('motion-off');
      motionToggle.setAttribute('aria-pressed', 'true');
      if (buttonLabel) buttonLabel.textContent = 'Resume motion';
      const icon = $('.motion-icon', motionToggle);
      if (icon) icon.textContent = '▶';
    }
  }

  // The graphic is deliberately conceptual: a deterministic explainer, not an online solver or test-case rendering.
  const areaCount = $('#areaCount');
  const networkSvg = $('#networkSvg');
  if (areaCount && networkSvg) {
    const nodes = [
      [120,142],[225,102],[335,145],[445,105],[555,145],[665,102],[775,145],[880,105],
      [155,255],[270,225],[385,270],[500,230],[615,270],[730,225],[845,260],
      [120,385],[230,355],[340,405],[450,360],[560,405],[670,360],[780,405],[890,360]
    ];
    const edges = [
      [0,1],[1,2],[2,3],[3,4],[4,5],[5,6],[6,7],
      [0,8],[1,9],[2,9],[2,10],[3,10],[3,11],[4,11],[4,12],[5,12],[5,13],[6,13],[6,14],[7,14],
      [8,9],[9,10],[10,11],[11,12],[12,13],[13,14],
      [8,15],[8,16],[9,16],[9,17],[10,17],[10,18],[11,18],[11,19],[12,19],[12,20],[13,20],[13,21],[14,21],[14,22],
      [15,16],[16,17],[17,18],[18,19],[19,20],[20,21],[21,22]
    ];
    const areaLayer = $('#areaLayer');
    const edgeLayer = $('#edgeLayer');
    const nodeLayer = $('#nodeLayer');
    const particleLayer = $('#particleLayer');
    const labelLayer = $('#labelLayer');
    const palette = ['#48e0ba', '#75aaff', '#f0c16e', '#c889ff'];
    const NS = 'http://www.w3.org/2000/svg';
    const make = (tag, attrs = {}) => {
      const element = document.createElementNS(NS, tag);
      Object.entries(attrs).forEach(([key, value]) => element.setAttribute(key, String(value)));
      return element;
    };
    const areaFor = (x, count) => Math.min(count - 1, Math.floor(x / 1000 * count));
    const renderNetwork = () => {
      const count = Number(areaCount.value);
      const bounds = [0, ...Array.from({ length: count - 1 }, (_, i) => (i + 1) * 1000 / count), 1000];
      [areaLayer, edgeLayer, nodeLayer, particleLayer, labelLayer].forEach((layer) => { if (layer) layer.replaceChildren(); });
      if (!areaLayer || !edgeLayer || !nodeLayer || !particleLayer || !labelLayer) return;

      for (let area = 0; area < count; area++) {
        const left = bounds[area];
        const right = bounds[area + 1];
        const center = (left + right) / 2;
        const halo = make('ellipse', { cx: center, cy: 266, rx: (right - left) * .55, ry: 228, fill: palette[area], opacity: '.055', class: 'area-halo' });
        areaLayer.append(halo);
        const tag = make('text', { x: left + 23, y: 31, class: 'area-tag', fill: palette[area] });
        tag.textContent = `AREA 0${area + 1}`;
        labelLayer.append(tag);
      }

      let tieCount = 0;
      edges.forEach(([from, to], index) => {
        const [x1, y1] = nodes[from];
        const [x2, y2] = nodes[to];
        const isTie = areaFor(x1, count) !== areaFor(x2, count);
        if (isTie) tieCount += 1;
        const curve = (x1 === x2 || y1 === y2) ? `M ${x1} ${y1} L ${x2} ${y2}` : `M ${x1} ${y1} Q ${(x1 + x2) / 2 + (index % 2 ? 10 : -10)} ${(y1 + y2) / 2} ${x2} ${y2}`;
        edgeLayer.append(make('path', { d: curve, class: isTie ? 'network-edge tie-line' : 'network-edge', 'data-edge': `${from}-${to}` }));
        if (isTie && index % 2 === 0) {
          const particle = make('circle', { r: 2.2, class: 'network-particle' });
          const motion = make('animateMotion', { dur: `${2.7 + (index % 4) * .4}s`, repeatCount: 'indefinite', path: curve, begin: `${(index % 5) * -.42}s` });
          particle.append(motion);
          particleLayer.append(particle);
        }
      });

      nodes.forEach(([x, y], index) => {
        const area = areaFor(x, count);
        const group = make('g', { 'aria-hidden': 'true' });
        const circle = make('circle', { cx: x, cy: y, r: 6.1, fill: palette[area], class: 'bus-node' });
        const core = make('circle', { cx: x, cy: y, r: 1.7, class: 'bus-core' });
        const label = make('text', { x: x + 8, y: y - 8, class: 'bus-label' });
        label.textContent = `b${String(index + 1).padStart(2, '0')}`;
        group.append(circle, core, label);
        nodeLayer.append(group);
      });

      const twoDigit = String(count).padStart(2, '0');
      const output = $('#areaCountOutput');
      const status = $('#partitionStatus');
      const readout = $('#networkReadout');
      if (output) output.textContent = twoDigit;
      if (status) status.textContent = twoDigit;
      if (readout) readout.textContent = `${twoDigit} AREAS · ${String(tieCount).padStart(2, '0')} BOUNDARY LINKS`;
      networkSvg.setAttribute('aria-label', `Illustrative transmission network divided into ${count} areas with ${tieCount} boundary branches`);
      const title = $('#networkTitle');
      const desc = $('#networkDesc');
      if (title) title.textContent = `Illustrative transmission network divided into ${count} areas`;
      if (desc) desc.textContent = `A conceptual network of bus nodes and branches. ${count} area colors mark the illustrative grouping; amber marks branches crossing boundaries. This is not a specific test case.`;
      if (document.body.classList.contains('motion-off') && typeof networkSvg.pauseAnimations === 'function') networkSvg.pauseAnimations();
    };
    areaCount.addEventListener('input', renderNetwork);
    renderNetwork();
  }

  const models = {
    hierarchical: {
      eyebrow: 'AREA GRAPH + LOCAL EXPERTS', count: '01 / 04', title: 'Proposed hierarchical model',
      description: 'Area-level features pass through a global GNN. Its area embeddings are concatenated with bus-local inputs, then area-specific MLPs predict generator and bus-level outputs.',
      flow: [['Area aggregates','load · renewable · size'],['Global GNN','area embeddings'],['Local MLPs','per-area bus inputs'],['Pg · Qg · Vm · θ','combined outputs']],
      note: 'The attached synthetic script implements this as an area-graph embedding plus local MLP heads. It does not train on OPF-solver labels.'
    },
    uncoordinated: {
      eyebrow: 'INDEPENDENT LOCAL MODELS', count: '02 / 04', title: 'Uncoordinated decoupled model',
      description: 'Each area has its own local MLP. The supplied implementation feeds each model local load and renewable features, without the global area-graph embedding used by the hierarchical variant.',
      flow: [['Area 01 inputs','local P · Q · RES'],['Local MLPs','independent'],['Area 02 inputs','local P · Q · RES'],['Merged outputs','per-area heads']],
      note: 'The script uses this as a decoupled comparator. It is not evidence that one configuration outperforms another; no metric values are supplied here.'
    },
    pignn: {
      eyebrow: 'BUS GRAPH MESSAGE PASSING', count: '03 / 04', title: 'Monolithic PI-GNN',
      description: 'The full bus-level feature tensor is processed on the bus adjacency graph. Node representations then feed bus heads and generator heads attached to generator buses.',
      flow: [['Full-grid inputs','all bus features'],['Bus graph','neighbor message'],['Bus / gen heads','node representations'],['Pg · Qg · Vm · θ','full output vector']],
      note: '“PI-GNN” is the comparator name in this script. Its synthetic target generation remains analytical; the name does not mean OPF labels are used.'
    },
    mlp: {
      eyebrow: 'FULL-NETWORK MAPPING', count: '04 / 04', title: 'Monolithic MLP',
      description: 'A dense network maps the concatenated full-grid input directly to a full vector of generator dispatch and bus state targets, without an explicit area or graph layer.',
      flow: [['Full-grid inputs','P · Q · RES'],['Dense layers','global mapping'],['Dense layers','global mapping'],['Pg · Qg · Vm · θ','full output vector']],
      note: 'This is the non-graph baseline included in the attached code. Architecture alone does not supply a performance ranking.'
    }
  };
  const tabButtons = $$('.model-tab');
  const panel = $('#modelPanel');
  const renderModel = (key) => {
    const model = models[key];
    if (!model || !panel) return;
    $('#modelEyebrow').textContent = model.eyebrow;
    $('#modelCount').textContent = model.count;
    $('#modelTitle').textContent = model.title;
    $('#modelDescription').textContent = model.description;
    $('#modelNote p').textContent = model.note;
    panel.setAttribute('aria-labelledby', `tab-${key}`);
    const flow = $('#modelFlow');
    flow.replaceChildren();
    model.flow.forEach(([title, subtitle], index) => {
      const step = document.createElement('div');
      step.className = `flow-step${index === 0 ? ' is-lit' : ''}`;
      const heading = document.createElement('span');
      heading.textContent = title;
      const detail = document.createElement('small');
      detail.textContent = subtitle;
      step.append(heading, detail);
      flow.append(step);
    });
  };
  tabButtons.forEach((button, index) => {
    button.addEventListener('click', () => {
      tabButtons.forEach((other) => {
        const active = other === button;
        other.classList.toggle('is-active', active);
        other.setAttribute('aria-selected', String(active));
        other.tabIndex = active ? 0 : -1;
      });
      renderModel(button.dataset.model);
    });
    button.addEventListener('keydown', (event) => {
      if (!['ArrowDown', 'ArrowUp', 'ArrowRight', 'ArrowLeft'].includes(event.key)) return;
      event.preventDefault();
      const dir = ['ArrowDown', 'ArrowRight'].includes(event.key) ? 1 : -1;
      const next = tabButtons[(index + dir + tabButtons.length) % tabButtons.length];
      next.focus(); next.click();
    });
  });
  renderModel('hierarchical');

  // Dedicated code page: the response is inserted only as text, never as executable markup.
  const source = $('#sourceCode');
  const codeStatus = $('#codeStatus');
  if (source) {
    fetch('./code.py')
      .then((response) => { if (!response.ok) throw new Error(`HTTP ${response.status}`); return response.text(); })
      .then((text) => {
        source.replaceChildren();
        const lines = text.replace(/\r\n/g, '\n').split('\n');
        const fragment = document.createDocumentFragment();
        lines.forEach((line) => {
          const span = document.createElement('span');
          span.className = 'code-line';
          span.textContent = line || ' ';
          fragment.append(span);
        });
        source.append(fragment);
        if (codeStatus) codeStatus.textContent = `${lines.length} lines loaded · served as text · not executed in the browser`;
      })
      .catch((error) => {
        if (codeStatus) codeStatus.textContent = `Could not load code.py (${error.message}). Use the download link above.`;
      });
  }
  const copyButton = $('#copyCode');
  if (copyButton && source) {
    copyButton.addEventListener('click', async () => {
      const text = source.innerText;
      try {
        await navigator.clipboard.writeText(text);
        copyButton.textContent = 'Copied';
        window.setTimeout(() => { copyButton.textContent = 'Copy source'; }, 1600);
      } catch {
        const range = document.createRange();
        range.selectNodeContents(source);
        const selection = window.getSelection();
        selection.removeAllRanges(); selection.addRange(range);
        copyButton.textContent = 'Select and copy';
      }
    });
  }
})();
