/* Playback-synced anatomical review cues from flagged motion windows. */
(() => {
  'use strict';
  const finite = Number.isFinite;
  function visibleChecks(checks) {
    return (checks || []).filter(c => c.status === 'complete' && finite(c.score));
  }
  const heatmapKeys = new Set(['blinking', 'lips', 'mouth_speech']);
  function heatmapChecks(checks, capabilities = []) {
    return visibleChecks(checks).filter(c => heatmapKeys.has(c.key) || (['boundary', 'expression'].includes(c.key) && capabilities.includes(c.key)));
  }
  function intervals(check) {
    return (check.intervals || []).filter(w => finite(w.start_seconds) && finite(w.end_seconds) && w.start_seconds >= 0 && w.end_seconds > w.start_seconds);
  }
  function flaggedWindows(check, duration = Infinity) {
    const unique = new Map();
    for (const w of intervals(check)) {
      const end = Math.min(w.end_seconds, duration);
      if (end > w.start_seconds) unique.set(w.start_seconds + ':' + end, {...w, end_seconds:end});
    }
    return [...unique.values()].sort((a,b) => a.start_seconds-b.start_seconds || a.end_seconds-b.end_seconds);
  }
  function reviewStart(samples, key, window) {
    const field = {boundary:'boundary_regions',expression:'expression_regions'}[key];
    if (!field) return window.start_seconds;
    const sample = samples.find(s => s.time >= window.start_seconds && s.time <= Math.min(window.end_seconds,window.start_seconds+.25) &&
      (s[field] || []).some(r => finite(r.strength) && r.strength >= .06));
    return sample ? sample.time : window.start_seconds;
  }
  function activeChecks(checks, time, key = 'all') {
    return checks.filter(c => key === 'all' || key === c.key).flatMap(c => {
      const windows = intervals(c).filter(w => w.start_seconds <= time && time <= w.end_seconds);
      return windows.length ? [{...c, intensity: Math.max(...windows.map(w => finite(w.score) ? w.score : c.score))}] : [];
    });
  }
  function motionSegments(checks) {
    checks = visibleChecks(checks);
    const boundaries = [...new Set(checks.flatMap(c => intervals(c).flatMap(w => [w.start_seconds, w.end_seconds])))].sort((a, b) => a - b);
    const result = [];
    for (let i = 1; i < boundaries.length; i++) {
      const start = boundaries[i - 1], end = boundaries[i];
      const active = activeChecks(checks, (start + end) / 2);
      if (active.length) result.push({start, end, names: active.map(c => c.name)});
    }
    return result;
  }
  function geometryAt(samples, time, maxGap = .16) {
    if (!samples.length) return null;
    let lo = 0, hi = samples.length;
    while (lo < hi) { const mid = (lo + hi) >>> 1; if (samples[mid].time < time) lo = mid + 1; else hi = mid; }
    const a = samples[lo - 1], b = samples[lo];
    if (a && b && b.time - a.time <= maxGap) {
      const f = (time - a.time) / Math.max(b.time - a.time, .000001), result = {};
      for (const key of ['face', 'left_eye', 'right_eye', 'mouth', 'eye_width', 'mouth_width']) {
        result[key] = Array.isArray(a[key]) ? a[key].map((x, i) => x + (b[key][i] - x) * f) : a[key] + (b[key] - a[key]) * f;
      }
      for (const key of ['boundary_regions', 'expression_regions']) {
        const old = new Map((a[key] || []).map(r => [r.id,r]));
        result[key] = (b[key] || []).filter(r => old.has(r.id)).map(r => {
          const prior = old.get(r.id), value = {...r, strength:prior.strength+(r.strength-prior.strength)*f};
          for (const field of ['center','radius']) if (r[field]) value[field]=r[field].map((x,i)=>prior[field][i]+(x-prior[field][i])*f);
          if (r.points && prior.points?.length === r.points.length) value.points=r.points.map((p,i)=>p.map((x,j)=>prior.points[i][j]+(x-prior.points[i][j])*f));
          return value;
        });
      }
      return result;
    }
    const nearest = [a, b].filter(Boolean).sort((x, y) => Math.abs(x.time - time) - Math.abs(y.time - time))[0];
    return nearest && Math.abs(nearest.time - time) <= Math.min(maxGap / 2, .11) ? nearest : null;
  }
  function fitRect(width, height, videoWidth, videoHeight) {
    if (!videoWidth || !videoHeight) return null;
    const scale = Math.min(width / videoWidth, height / videoHeight);
    return {x: (width - videoWidth * scale) / 2, y: (height - videoHeight * scale) / 2, width: videoWidth * scale, height: videoHeight * scale};
  }
  class MotionHeatmap {
    constructor(player) {
      this.video = player; this.canvas = document.getElementById('motion-heatmap'); this.ctx = this.canvas.getContext('2d');
      this.controls = document.getElementById('motion-controls'); this.filter = document.getElementById('motion-filter');
      this.toggle = document.getElementById('motion-toggle'); this.status = document.getElementById('motion-now');
      this.previous = document.getElementById('motion-previous'); this.next = document.getElementById('motion-next');
      this.checks = []; this.allChecks = []; this.reviewKey = null; this.samples = []; this.geometryStatus = 'unavailable'; this.maxGap = .16; this.raf = 0;
      this.filter.onchange = () => { this.reviewKey=null;this.toggle.checked=true;this.draw(); };
      this.toggle.onchange = () => { this.reviewKey=null;this.draw(); };
      this.previous.onclick = () => this.jump(-1); this.next.onclick = () => this.jump(1);
      this.tick = () => { this.draw(); if (!player.paused && !player.ended) this.raf = requestAnimationFrame(this.tick); };
      player.addEventListener('play', () => { cancelAnimationFrame(this.raf); this.tick(); });
      for (const event of ['seeked', 'timeupdate', 'loadedmetadata', 'pause', 'ended', 'resize']) player.addEventListener(event, () => this.draw());
      new ResizeObserver(() => this.draw()).observe(player);
      document.addEventListener('fullscreenchange', () => this.draw());
      document.getElementById('video-expand').onclick = async () => {
        const stage = document.getElementById('video-stage');
        try { if (document.fullscreenElement) await document.exitFullscreen(); else await stage.requestFullscreen(); } catch (_) { /* Native playback remains available. */ }
      };
    }
    clear() {
      this.checks = []; this.allChecks=[];this.reviewKey=null;this.samples = []; this.controls.hidden = true; this.canvas.hidden = true;
      this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height); cancelAnimationFrame(this.raf);
    }
    setData(motion, geometry) {
      this.allChecks=visibleChecks(motion?.classifiers);this.reviewKey=null;
      this.checks = heatmapChecks(this.allChecks,geometry?.capabilities); this.samples = geometry?.samples || [];
      this.geometryStatus = geometry?.status || 'unavailable'; this.maxGap = geometry?.maximum_interpolation_gap_seconds || .16;
      this.filter.replaceChildren(new Option('All visual highlights', 'all'));
      for (const c of this.checks) this.filter.append(new Option(c.name, c.key));
      this.controls.hidden = !this.checks.length; this.canvas.hidden = !this.checks.length;
      this.toggle.checked = true; this.toggle.disabled = this.geometryStatus !== 'ready'; this.draw();
    }
    focusCheck(key) {
      if (this.checks.some(c=>c.key===key)) { this.reviewKey=null;this.filter.value=key;this.toggle.checked=this.geometryStatus==='ready'; }
      else { this.reviewKey=key;this.filter.value='all';this.toggle.checked=false; }
      this.draw();
    }
    times() {
      return [...new Set(this.checks.filter(c => this.filter.value === 'all' || c.key === this.filter.value)
        .flatMap(c => intervals(c).map(w => w.start_seconds)))].sort((a, b) => a - b);
    }
    jump(direction) {
      const t = this.video.currentTime, times = this.times();
      const next = direction > 0 ? times.find(x => x > t + .05) : times.slice().reverse().find(x => x < t - .05);
      if (next !== undefined) { this.video.currentTime = next; this.draw(); }
    }
    glow(cx, cy, rx, ry, strength) {
      const c = this.ctx; if (rx <= 0 || ry <= 0) return;
      c.save(); c.translate(cx, cy); c.scale(rx, ry);
      const g = c.createRadialGradient(0, 0, 0, 0, 0, 1);
      g.addColorStop(0, `rgba(255,98,38,${strength})`); g.addColorStop(.35, `rgba(255,156,38,${strength * .85})`);
      g.addColorStop(.72, `rgba(255,195,65,${strength * .35})`); g.addColorStop(1, 'rgba(255,195,65,0)');
      c.fillStyle = g; c.fillRect(-1, -1, 2, 2); c.restore();
    }
    draw() {
      const v = this.video, width = v.clientWidth, height = v.clientHeight, dpr = window.devicePixelRatio || 1;
      if (this.canvas.width !== Math.round(width * dpr) || this.canvas.height !== Math.round(height * dpr)) {
        this.canvas.width = Math.round(width * dpr); this.canvas.height = Math.round(height * dpr);
      }
      const c = this.ctx; c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, width, height);
      if (!this.checks.length) return;
      const time = v.currentTime, times = this.times();
      this.previous.disabled = !times.some(t => t < time - .05); this.next.disabled = !times.some(t => t > time + .05);
      const active = activeChecks(this.checks, time, this.filter.value);
      this.status.textContent = active.length ? active.map(a => a.name).join(' · ') : 'No visual highlights at this moment';
      if(this.reviewKey&&!this.toggle.checked){
        const check=this.allChecks.find(c=>c.key===this.reviewKey);
        this.status.textContent=(check?.name||'Motion check')+' · '+(activeChecks(this.allChecks,time,this.reviewKey).length?'Flagged window':'No flag at this moment');
      }
      if (this.geometryStatus === 'unavailable' && active.length) this.status.textContent += ' · Highlights unavailable';
      if (!this.toggle.checked) return;
      const face = geometryAt(this.samples, time, this.maxGap), rect = fitRect(width, height, v.videoWidth, v.videoHeight);
      if (!face || !rect || !active.length) return;
      c.save(); c.beginPath(); c.rect(rect.x, rect.y, rect.width, rect.height); c.clip();
      const point = p => [rect.x + p[0] * rect.width, rect.y + p[1] * rect.height];
      const zones = new Map();
      for (const check of active) {
        const zone = check.key === 'blinking' ? 'eyes' : ['boundary','expression'].includes(check.key) ? check.key : 'mouth';
        zones.set(zone, Math.max(zones.get(zone) || 0, Math.min(1, Math.max(0, check.intensity))));
      }
      if(zones.has('boundary')){
        for(const region of face.boundary_regions||[]){
          if(!finite(region.strength)||region.strength<.06||region.points.length<2)continue;
          c.save();c.beginPath();region.points.forEach((p,i)=>{const[x,y]=point(p);if(i)c.lineTo(x,y);else c.moveTo(x,y);});
          c.lineWidth=Math.max(2,face.face[2]*rect.width*.035);c.lineCap='round';c.lineJoin='round';
          c.strokeStyle=`rgba(255,${Math.round(190-region.strength*80)},55,${(.25+.5*region.strength)*zones.get('boundary')})`;
          c.shadowColor='#ffb342';c.shadowBlur=5*region.strength;c.stroke();c.restore();
        }
      }
      if(zones.has('expression')){
        for(const region of face.expression_regions||[]){
          if(!finite(region.strength)||region.strength<.06)continue;
          this.glow(...point(region.center),region.radius[0]*rect.width,region.radius[1]*rect.height,(.18+.35*zones.get('expression'))*region.strength);
        }
      }
      for (const zone of ['eyes', 'mouth']) {
        if (!zones.has(zone)) continue;
        const opacity = .22 + zones.get(zone) * .38;
        if (zone === 'eyes') for (const key of ['left_eye', 'right_eye']) this.glow(...point(face[key]), face.eye_width * rect.width * 1.15, face.eye_width * rect.width * .8, opacity);
        else this.glow(...point(face.mouth), face.mouth_width * rect.width * .85, face.mouth_width * rect.width * .62, opacity);
      }
      c.restore();
    }
  }
  const helpers = {visibleChecks, heatmapChecks, activeChecks, flaggedWindows, reviewStart, motionSegments, geometryAt, fitRect};
  if (typeof module !== 'undefined' && module.exports) module.exports = helpers;
  else { window.MotionHeatmap = MotionHeatmap; window.MotionReview = helpers; }
})();
