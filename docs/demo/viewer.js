(() => {
  "use strict";
  const select = id => document.getElementById(id);
  const range = select("step");
  const button = select("play");
  const frame = select("frame");
  const status = select("load-status");
  const retry = select("retry");
  const manifestUrl = new URL("frames/manifest.json", document.baseURI);
  const images = new Map();
  let frames = [];
  let target = 0;
  let revision = 0;
  let playing = false;
  let timer;

  if (new URLSearchParams(location.search).get("embed") === "1") {
    document.documentElement.classList.add("embedded");
    if (window.parent !== window && "ResizeObserver" in window) {
      const resize = () => window.parent.postMessage({
        type: "repoint-trajectory-size", height: Math.ceil(document.body.getBoundingClientRect().height)
      }, "*");
      new ResizeObserver(resize).observe(document.body);
    }
  }

  function loadImage(index) {
    if (images.has(index)) return images.get(index);
    const data = frames[index];
    const image = new Image();
    image.alt = `Point cloud at diffusion step ${data.step} over the reference SMPL body.`;
    image.decoding = "async";
    image.src = new URL(data.file, manifestUrl).href;
    const loaded = image.decode().then(() => image).catch(error => {
      images.delete(index);
      throw error;
    });
    images.set(index, loaded);
    return loaded;
  }

  function setPlaying(value) {
    clearTimeout(timer);
    playing = value;
    button.classList.toggle("playing", value);
    select("play-label").textContent = value ? "Pause" : "Play";
    button.setAttribute("aria-label", value ? "Pause trajectory" : "Play trajectory");
  }

  async function show(index) {
    target = index;
    const requested = ++revision;
    const step = frames[index].step;
    range.value = index;
    range.setAttribute("aria-valuetext", `Step ${step} of ${frames.length - 1}`);
    range.style.setProperty("--progress", `${100 * index / (frames.length - 1)}%`);
    retry.hidden = true;
    status.hidden = true;
    const pending = setTimeout(() => {
      if (requested === revision) {
        status.textContent = `Loading step ${step}…`;
        status.hidden = false;
      }
    }, 180);
    try {
      const image = await loadImage(index);
      if (requested !== revision) return;
      frame.replaceChildren(image);
      select("step-now").textContent = step;
      status.hidden = true;
      if (playing && index + 1 < frames.length) {
        timer = setTimeout(() => show(index + 1), 120);
      } else if (playing) {
        setPlaying(false);
      }
    } catch {
      if (requested !== revision) return;
      setPlaying(false);
      status.textContent = `Could not load step ${step}.`;
      status.hidden = false;
      retry.hidden = false;
    } finally {
      clearTimeout(pending);
    }
  }

  async function initialize() {
    retry.hidden = true;
    status.hidden = false;
    status.textContent = "Loading trajectory…";
    try {
      const response = await fetch(manifestUrl);
      if (!response.ok) throw new Error("Trajectory request failed");
      const data = await response.json();
      if (!Array.isArray(data.frames) || !Number.isInteger(data.steps) || data.steps < 1 ||
          data.frames.length !== data.steps + 1 ||
          !data.frames.every((item, i) => item.step === i && typeof item.file === "string" && item.file)) {
        throw new Error("Inconsistent trajectory index");
      }
      frames = data.frames;
      range.max = data.steps;
      select("step-end").textContent = data.steps;
      await show(0);
      range.disabled = false;
      button.disabled = false;
      // Cache near-future frames with bounded concurrency while scrubbing stays available.
      let next = 1;
      async function preload() {
        while (next < frames.length) {
          const index = next++;
          try { await loadImage(index); } catch { /* Retry on selection. */ }
        }
      }
      if (!navigator.connection?.saveData) {
        preload();
        preload();
      }
    } catch {
      status.textContent = "Could not load the trajectory.";
      status.hidden = false;
      retry.hidden = false;
    }
  }

  range.addEventListener("input", () => {
    setPlaying(false);
    show(Number(range.value));
  });
  button.addEventListener("click", () => {
    if (playing) {
      setPlaying(false);
    } else {
      setPlaying(true);
      show(target === frames.length - 1 ? 0 : target + 1);
    }
  });
  retry.addEventListener("click", () => frames.length ? show(target) : initialize());
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) setPlaying(false);
  });
  initialize();
})();
