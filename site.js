const pretrainingRing = document.querySelector(".pretraining-ring");

if (pretrainingRing && "IntersectionObserver" in window && matchMedia("(prefers-reduced-motion: no-preference)").matches) {
  pretrainingRing.classList.add("is-pending");
  const ringObserver = new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) return;
    pretrainingRing.classList.replace("is-pending", "is-visible");
    ringObserver.disconnect();
  }, {threshold: .5});
  ringObserver.observe(pretrainingRing);
}

const pretrainingSamples = document.querySelector("#pretraining-samples");
const pretrainingPlayer = document.querySelector(".pretraining-player");

if (pretrainingSamples && typeof pretrainingPlayer?.showModal === "function") {
  const playerTitle = pretrainingPlayer.querySelector("#pretraining-player-title");
  const playerVideo = pretrainingPlayer.querySelector("video");

  pretrainingSamples.addEventListener("click", event => {
    const clip = event.target.closest(".pretraining-clip");
    if (!clip || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    playerTitle.textContent = clip.querySelector(".pretraining-clip-label").textContent;
    playerVideo.src = clip.href;
    pretrainingPlayer.showModal();
    playerVideo.play().catch(() => {});
  });

  pretrainingPlayer.addEventListener("close", () => {
    playerVideo.pause();
    playerVideo.removeAttribute("src");
    playerVideo.load();
  });
}
