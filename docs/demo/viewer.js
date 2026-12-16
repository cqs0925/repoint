(() => {
  const video = document.getElementById("trajectory");
  const slider = document.getElementById("step");
  const output = document.getElementById("step-now");
  const controls = document.getElementById("exact-controls");
  const query = new URLSearchParams(location.search);
  const lastStep = Number(slider.max);
  const fps = 4;

  if (query.get("embed") === "1") {
    document.documentElement.classList.add("embedded");
    if (window.parent !== window && window.ResizeObserver) {
      new ResizeObserver(() => {
        parent.postMessage({type: "repoint-trajectory-size", height: Math.ceil(document.body.getBoundingClientRect().height)}, "*");
      }).observe(document.body);
    }
  }

  function display(step) {
    slider.value = step;
    output.value = step + " / " + lastStep;
    slider.setAttribute("aria-valuetext", "Step " + step + " of " + lastStep);
  }

  function saveStep(step) {
    const url = new URL(location.href);
    url.searchParams.set("step", step);
    if (url.href !== location.href) history.replaceState(null, "", url);
  }

  function stepAt(time) {
    return Math.max(0, Math.min(lastStep, Math.floor(time * fps)));
  }

  function seek(step) {
    video.pause();
    // Seek inside the frame so rounding at a frame boundary cannot show its predecessor.
    video.currentTime = step === 0 ? 0 : (step + .5) / fps;
    display(step);
    saveStep(step);
  }

  function ready() {
    controls.hidden = false;
    const initial = Number(query.get("step"));
    if (Number.isInteger(initial) && initial > 0) seek(Math.min(initial, lastStep));
    else display(stepAt(video.currentTime));
  }

  slider.addEventListener("input", () => seek(Number(slider.value)));
  video.addEventListener("timeupdate", () => {
    if (!video.seeking) display(stepAt(video.currentTime));
  });
  for (const event of ["seeked", "pause", "ended"]) {
    video.addEventListener(event, () => {
      if (video.seeking) return;
      const step = stepAt(video.currentTime);
      display(step);
      saveStep(step);
    });
  }
  video.addEventListener("error", () => { controls.hidden = true; });
  if (video.readyState >= 1) ready();
  else video.addEventListener("loadedmetadata", ready, {once: true});
})();
