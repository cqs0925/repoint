(() => {
  "use strict";
  const select = id => document.getElementById(id);
  const range = select("step");
  const play = select("play");
  const frame = select("frame");
  const status = select("load-status");
  const retry = select("retry");
  const panels = Array.from(frame.querySelectorAll(".image"));
  const manifestUrl = new URL("frames/manifest.json", document.baseURI);
  const images = new Map();
  let modalities = new Map();
  let target = 0;
  let revision = 0;
  let playing = false;
  let timer;
  let urlTimer;

  if (new URLSearchParams(location.search).get("embed") === "1") {
    document.documentElement.classList.add("embedded");
    if (window.parent !== window && "ResizeObserver" in window) {
      const resize = () => window.parent.postMessage({
        type: "repoint-trajectory-size", height: Math.ceil(document.body.getBoundingClientRect().height)
      }, "*");
      new ResizeObserver(resize).observe(document.body);
    }
  }

  function saveLocation() {
    clearTimeout(urlTimer);
    if (!modalities.size) return;
    const url = new URL(location.href);
    url.searchParams.delete("modality");
    url.searchParams.set("step", target);
    if (url.href !== location.href) history.replaceState(null, "", url);
  }

  function loadImage(item, view, sensorLabel) {
    const path = item[view];
    if (images.has(path)) return images.get(path);
    const image = new Image();
    image.alt = `${sensorLabel}, ${view} view at diffusion step ${item.step}, over the reference SMPL mesh.`;
    image.decoding = "async";
    image.src = new URL(path, manifestUrl).href;
    const loaded = image.decode().then(() => image).catch(error => {
      if (images.get(path) === loaded) images.delete(path);
      throw error;
    });
    images.set(path, loaded);
    // Keep enough decoded images for several six-view steps on small devices.
    if (images.size > 28) images.delete(images.keys().next().value);
    return loaded;
  }

  function setPlaying(value) {
    clearTimeout(timer);
    playing = value;
    play.classList.toggle("playing", value);
    select("play-label").textContent = value ? "Pause" : "Play";
    play.setAttribute("aria-label", value ? "Pause trajectory" : "Play trajectory");
  }

  function loadPanel(panel, step) {
    const sensor = modalities.get(panel.dataset.sensor);
    return loadImage(sensor.frames[step], panel.dataset.view, sensor.label);
  }

  function warmNext(step) {
    if (step >= Number(range.max) || navigator.connection?.saveData) return;
    panels.forEach(panel => loadPanel(panel, step + 1).catch(() => {}));
  }

  async function show(step) {
    target = step;
    const requested = ++revision;
    const last = Number(range.max);
    range.value = step;
    range.setAttribute("aria-valuetext", `Step ${step} of ${last}`);
    range.style.setProperty("--progress", `${100 * step / last}%`);
    frame.setAttribute("aria-busy", "true");
    retry.hidden = true;
    status.hidden = true;
    const pending = setTimeout(() => {
      if (requested === revision) {
        status.textContent = `Loading step ${step}…`;
        status.hidden = false;
      }
    }, 150);
    try {
      const loaded = await Promise.all(panels.map(panel => loadPanel(panel, step)));
      if (requested !== revision) return;
      // Decode the entire step before replacing its six images in the same paint.
      panels.forEach((panel, index) => panel.replaceChildren(loaded[index]));
      select("step-now").textContent = step;
      frame.dataset.step = step;
      frame.setAttribute("aria-busy", "false");
      status.hidden = true;
      warmNext(step);
      if (playing && step < last) timer = setTimeout(() => show(step + 1), 120);
      else if (playing) { setPlaying(false); saveLocation(); }
    } catch {
      if (requested !== revision) return;
      setPlaying(false);
      frame.setAttribute("aria-busy", "false");
      status.textContent = `Could not load step ${step}.`;
      status.hidden = false;
      retry.hidden = false;
    } finally {
      clearTimeout(pending);
    }
  }

  function readLocation() {
    const params = new URLSearchParams(location.search);
    const raw = params.get("step");
    const index = raw !== null && /^\d+$/.test(raw) ? Number(raw) : 0;
    return show(Math.min(index, Number(range.max)));
  }

  async function initialize() {
    retry.hidden = true;
    status.hidden = false;
    status.textContent = "Loading trajectories…";
    try {
      const response = await fetch(manifestUrl);
      if (!response.ok) throw new Error("Trajectory request failed");
      const data = await response.json();
      if (data.steps !== 50 || data.points !== 3000 || !Array.isArray(data.modalities)) {
        throw new Error("Invalid trajectory manifest");
      }
      const lookup = new Map(data.modalities.map(sensor => [sensor.id, sensor]));
      for (const panel of panels) {
        const sensor = lookup.get(panel.dataset.sensor);
        const view = panel.dataset.view;
        if (!sensor || !Array.isArray(sensor.frames) || sensor.frames.length !== data.steps + 1 ||
            !sensor.frames.every((item, step) => item.step === step && typeof item[view] === "string" && item[view])) {
          throw new Error("Incomplete trajectory");
        }
      }
      modalities = lookup;
      range.max = data.steps;
      select("step-end").textContent = data.steps;
      range.disabled = false;
      play.disabled = false;
      setPlaying(false);
      await readLocation();
    } catch {
      status.textContent = "Could not load the trajectories.";
      status.hidden = false;
      retry.hidden = false;
    }
  }

  range.addEventListener("input", () => {
    setPlaying(false);
    show(Number(range.value));
    clearTimeout(urlTimer);
    urlTimer = setTimeout(saveLocation, 180);
  });
  range.addEventListener("change", saveLocation);
  play.addEventListener("click", () => {
    if (playing) {
      setPlaying(false);
      saveLocation();
    } else {
      setPlaying(true);
      show(target === Number(range.max) ? 0 : target + 1);
    }
  });
  retry.addEventListener("click", () => modalities.size ? show(target) : initialize());
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && playing) { setPlaying(false); saveLocation(); }
  });
  window.addEventListener("popstate", () => {
    if (modalities.size) { setPlaying(false); readLocation(); }
  });
  initialize();
})();
