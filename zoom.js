() => {
  // Ctrl + mouse wheel zooms the result preview around the cursor; drag to pan
  // while zoomed; double-click (or a new result) resets. Ctrl+wheel elsewhere
  // still zooms the page as usual.
  const MIN = 1, MAX = 32;
  const st = new WeakMap(); // img -> {z, x, y, src}

  const get = (img) => {
    let s = st.get(img);
    if (!s || s.src !== img.src) {
      s = { z: 1, x: 0, y: 0, src: img.src };
      st.set(img, s);
      apply(img, s);
    }
    return s;
  };

  const badge = (box, s) => {
    let b = box.querySelector(".zoom-badge");
    if (!b) {
      b = document.createElement("div");
      b.className = "zoom-badge";
      box.appendChild(b);
    }
    b.textContent = `${Math.round(s.z * 100)}%  ·  double-click to reset`;
    b.style.display = s.z > 1.001 ? "block" : "none";
  };

  const apply = (img, s) => {
    // keep the image covering its own frame (no panning off into empty space)
    const w = img.offsetWidth, h = img.offsetHeight;
    s.x = Math.min(0, Math.max(w - w * s.z, s.x));
    s.y = Math.min(0, Math.max(h - h * s.z, s.y));
    img.style.transformOrigin = "0 0";
    img.style.transform = s.z === 1 ? "" : `translate(${s.x}px, ${s.y}px) scale(${s.z})`;
    img.style.cursor = s.z > 1 ? "grab" : "";
    img.style.imageRendering = s.z >= 4 ? "pixelated" : "";
    const box = img.closest("#result-img");
    if (box) badge(box, s);
  };

  const target = (e) => {
    const box = e.target.closest && e.target.closest("#result-img");
    const img = box && box.querySelector("img");
    return img && img.src ? img : null;
  };

  // The touch-up editor zooms on Alt+wheel (its own built-in gesture). Turn
  // Ctrl+wheel over its canvas into Alt+wheel so both panels zoom the same way.
  document.addEventListener("wheel", (e) => {
    if (!e.ctrlKey || e.altKey) return;
    const canvas = e.target.closest && e.target.closest("#edit-grp canvas");
    if (!canvas) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    canvas.dispatchEvent(new WheelEvent("wheel", {
      bubbles: true, cancelable: true, composed: true,
      clientX: e.clientX, clientY: e.clientY, screenX: e.screenX, screenY: e.screenY,
      // its built-in step is only 5% per mouse-wheel notch; make it ~20%
      deltaX: e.deltaX, deltaY: Math.abs(e.deltaY) >= 50 ? e.deltaY * 4 : e.deltaY, deltaMode: e.deltaMode,
      altKey: true, ctrlKey: false, shiftKey: e.shiftKey, metaKey: false,
    }));
  }, { passive: false, capture: true });

  document.addEventListener("wheel", (e) => {
    if (!e.ctrlKey) return;
    const img = target(e);
    if (!img) return;
    e.preventDefault(); // stop the page itself from zooming
    const s = get(img);
    const r = img.getBoundingClientRect();
    const baseX = r.left - s.x, baseY = r.top - s.y;          // untransformed top-left
    const px = (e.clientX - baseX - s.x) / s.z;               // point under the cursor
    const py = (e.clientY - baseY - s.y) / s.z;
    const z = Math.min(MAX, Math.max(MIN, s.z * Math.exp(-e.deltaY * 0.0025)));
    s.x = e.clientX - baseX - px * z;
    s.y = e.clientY - baseY - py * z;
    s.z = z;
    apply(img, s);
  }, { passive: false, capture: true });

  let drag = null;
  document.addEventListener("pointerdown", (e) => {
    const img = target(e);
    if (!img || e.button !== 0) return;
    const s = get(img);
    if (s.z <= 1) return;
    e.preventDefault();
    drag = { img, s, x0: e.clientX - s.x, y0: e.clientY - s.y };
    img.style.cursor = "grabbing";
  }, true);
  document.addEventListener("pointermove", (e) => {
    if (!drag) return;
    drag.s.x = e.clientX - drag.x0;
    drag.s.y = e.clientY - drag.y0;
    apply(drag.img, drag.s);
  });
  document.addEventListener("pointerup", () => {
    if (drag) apply(drag.img, drag.s);
    drag = null;
  });
  document.addEventListener("dragstart", (e) => { if (target(e)) e.preventDefault(); }, true);
  document.addEventListener("dblclick", (e) => {
    const img = target(e);
    if (!img) return;
    const s = get(img);
    s.z = 1; s.x = 0; s.y = 0;
    apply(img, s);
  }, true);
}
