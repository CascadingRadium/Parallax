const welcome = document.querySelector(".welcome");
const welcomeScene = document.querySelector(".welcome-scene");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const storySteps = [...welcome.querySelectorAll("[data-chapter-target]")];
const chapterPositions = {upload: 0, walk: 0.48, cite: 0.92};
let parallaxFrame = 0;

function scrollTravel() {
  return Math.max(welcome.offsetHeight - welcomeScene.offsetHeight, 260);
}

function updateParallax() {
  parallaxFrame = 0;
  const progress = reducedMotion.matches ? 0 : Math.min(1, Math.max(0, -welcome.getBoundingClientRect().top / scrollTravel()));
  welcome.style.setProperty("--atmosphere-shift", `${progress * 72}px`);
  welcome.style.setProperty("--grid-shift", `${progress * 38}px`);
  const chapter = progress < 0.22 ? "upload" : progress < 0.62 ? "walk" : "cite";
  if (chapter !== welcome.dataset.chapter) {
    welcome.dataset.chapter = chapter;
    for (const step of storySteps) {
      if (step.dataset.chapterTarget === chapter) step.setAttribute("aria-current", "step");
      else step.removeAttribute("aria-current");
    }
  }
}

function scheduleParallax() {
  if (!parallaxFrame) parallaxFrame = requestAnimationFrame(updateParallax);
}

window.addEventListener("scroll", scheduleParallax, {passive: true});
window.addEventListener("resize", scheduleParallax, {passive: true});
reducedMotion.addEventListener("change", scheduleParallax);
for (const step of storySteps) {
  step.addEventListener("click", () => {
    const start = window.scrollY + welcome.getBoundingClientRect().top;
    window.scrollTo({top: start + chapterPositions[step.dataset.chapterTarget] * scrollTravel()});
  });
}
scheduleParallax();
