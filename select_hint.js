() => {
  // Live feedback in the touch-up editor: as soon as a brush stroke closes into a
  // loop (the same rule the server uses for smart select), the loop is shown as a
  // tinted area with a moving dashed outline and a "Smart select" tag. Loops you
  // finish stay marked until the view changes (zoom, pan, undo, apply, ...).
  const LOOP_GAP = 0.03;      // must match touchup.LOOP_GAP
  const MIN_LOOP_GAIN = 2.0;  // must match touchup.MIN_LOOP_GAIN
  const BRUSH = 20;           // editor default brush size (in canvas-image pixels)

  let overlay = null, ctx = null, host = null;
  let drawing = null;   // {pts, color, loop}
  let kept = [];        // finished loops: {poly, color}
  let raf = 0, dash = 0;

  // the drawing canvas (the editor also keeps a hidden one for cropping)
  const editorCanvas = (el) =>
    el && el.tagName === "CANVAS" && el.closest("#edit-grp") && el.parentElement.classList.contains("visible") ? el : null;
  const brushActive = () => {
    const b = document.querySelector('#edit-grp button[aria-label="Brush"]');
    return b && b.classList.contains("highlight");
  };
  const brushColor = () => {
    const c = document.querySelector('#edit-grp button[aria-label="Color"] svg');
    return c ? getComputedStyle(c).color : "rgb(52, 199, 89)";
  };
  const zoom = () => {
    const el = [...document.querySelectorAll("#edit-grp *")]
      .find((e) => e.children.length === 0 && /^\d+%$/.test(e.textContent.trim()));
    return el ? parseInt(el.textContent, 10) / 100 : 1;
  };
  const longSide = () => {
    const m = document.querySelector("#edit-meta [data-long]");
    return m ? +m.dataset.long : 2560;
  };

  const ensureOverlay = (canvas) => {
    const parent = canvas.parentElement;
    if (overlay && host === parent && overlay.isConnected) return;
    host = parent;
    if (getComputedStyle(parent).position === "static") parent.style.position = "relative";
    overlay = document.createElement("canvas");
    overlay.className = "select-hint";
    parent.appendChild(overlay);
    ctx = overlay.getContext("2d");
  };
  const fit = (canvas) => {
    const r = canvas.getBoundingClientRect(), pr = host.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    Object.assign(overlay.style, {
      left: `${r.left - pr.left}px`, top: `${r.top - pr.top}px`, width: `${r.width}px`, height: `${r.height}px`,
    });
    if (overlay.width !== Math.round(r.width * dpr)) overlay.width = Math.round(r.width * dpr);
    if (overlay.height !== Math.round(r.height * dpr)) overlay.height = Math.round(r.height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return r;
  };

  // Does the stroke close? Returns the enclosed polygon, or null.
  const findLoop = (pts) => {
    if (pts.length < 8) return null;
    const z = zoom();
    const thr = LOOP_GAP * longSide() * z;     // closing distance on screen
    const brush = BRUSH * z;
    const end = pts[pts.length - 1];
    // walk back from the end; the loop closes on any earlier point that is far enough
    // away along the stroke but close in space (also handles overshooting the start)
    let arc = 0;
    for (let i = pts.length - 2; i >= 0; i--) {
      arc += Math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]);
      if (arc < Math.max(3 * thr, 4 * brush)) continue;
      if (Math.hypot(pts[i][0] - end[0], pts[i][1] - end[1]) - brush <= thr) {
        const poly = pts.slice(i);
        let area = 0;
        for (let k = 0; k < poly.length; k++) {
          const [x1, y1] = poly[k], [x2, y2] = poly[(k + 1) % poly.length];
          area += x1 * y2 - x2 * y1;
        }
        area = Math.abs(area) / 2;
        return area >= MIN_LOOP_GAIN * arc * brush ? poly : null;
      }
    }
    return null;
  };

  const tint = (rgb, a) => rgb.replace(/^rgb\(([^)]+)\)$/, `rgba($1, ${a})`);
  const drawPoly = (poly, color) => {
    ctx.beginPath();
    poly.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.closePath();
    ctx.fillStyle = tint(color, 0.22);
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.setLineDash([7, 5]);
    ctx.strokeStyle = "rgba(0,0,0,.85)";
    ctx.lineDashOffset = -dash;
    ctx.stroke();
    ctx.strokeStyle = "#fff";
    ctx.lineDashOffset = -dash + 6;
    ctx.stroke();
    ctx.setLineDash([]);
  };
  const drawTag = (x, y, color) => {
    const text = color.includes("199") || color.includes("89)") ? "Smart select · keep" : "Smart select · remove";
    ctx.font = "600 12px system-ui, sans-serif";
    const w = ctx.measureText(text).width + 16;
    x = Math.min(x + 14, overlay.clientWidth - w - 4);
    y = Math.max(y - 30, 4);
    ctx.fillStyle = "rgba(20,20,22,.9)";
    ctx.beginPath();
    ctx.roundRect(x, y, w, 22, 6);
    ctx.fill();
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(x + 9, y + 11, 3.5, 0, 7);
    ctx.fill();
    ctx.fillStyle = "#fff";
    ctx.fillText(text, x + 16, y + 15);
  };

  const render = () => {
    raf = 0;
    if (!overlay || !overlay.isConnected) return;
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    const live = drawing && drawing.loop;
    kept.forEach((k) => drawPoly(k.poly, k.color));
    if (live) {
      drawPoly(drawing.loop, drawing.color);
      const [x, y] = drawing.pts[drawing.pts.length - 1];
      drawTag(x, y, drawing.color);
    }
    if (live || kept.length) {
      dash = (dash + 0.6) % 24;
      raf = requestAnimationFrame(render);
    }
  };
  const schedule = () => { if (!raf) raf = requestAnimationFrame(render); };
  const reset = () => {
    kept = [];
    drawing = null;
    if (ctx) ctx.clearRect(0, 0, overlay.width, overlay.height);
  };

  document.addEventListener("pointerdown", (e) => {
    const canvas = editorCanvas(e.target);
    if (!canvas || e.button !== 0 || !brushActive()) return;
    ensureOverlay(canvas);
    const r = fit(canvas);
    drawing = { canvas, r, color: brushColor(), pts: [[e.clientX - r.left, e.clientY - r.top]], loop: null };
  }, true);
  document.addEventListener("pointermove", (e) => {
    if (!drawing) return;
    const p = [e.clientX - drawing.r.left, e.clientY - drawing.r.top];
    const last = drawing.pts[drawing.pts.length - 1];
    if (Math.hypot(p[0] - last[0], p[1] - last[1]) < 2) return;
    drawing.pts.push(p);
    drawing.loop = findLoop(drawing.pts);
    schedule();
  }, true);
  document.addEventListener("pointerup", () => {
    if (!drawing) return;
    if (drawing.loop) kept.push({ poly: drawing.loop, color: drawing.color });
    drawing = null;
    schedule();
  }, true);

  // anything that moves the view or changes the strokes clears the marks
  document.addEventListener("wheel", (e) => { if (e.target.closest && e.target.closest("#edit-grp")) reset(); }, true);
  document.addEventListener("click", (e) => {
    const b = e.target.closest && e.target.closest("button");
    if (!b) return;
    const label = b.getAttribute("aria-label") || b.textContent.trim();
    if (/Pan|Zoom|Undo|Redo|Clear|Apply|Done|Edit/.test(label)) reset();
  }, true);
  window.addEventListener("resize", reset);
}
