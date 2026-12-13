const route = document.querySelector(".map");
const canvas = route.querySelector(".track");
const markers = [...route.querySelectorAll(".stop-marker")];
const context = canvas.getContext("2d");

function drawRoute() {
  const bounds = route.getBoundingClientRect();
  if (!context || !bounds.width || !bounds.height) return;

  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(bounds.width * scale);
  canvas.height = Math.round(bounds.height * scale);
  context.scale(scale, scale);
  context.lineWidth = 2;

  const style = getComputedStyle(route);
  context.strokeStyle = style.getPropertyValue("--accent");
  const vertical = style.getPropertyValue("--vertical").trim() === "1";
  const points = markers.map((marker) => {
    const position = marker.getBoundingClientRect();
    return [
      position.left + position.width / 2 - bounds.left,
      position.top + position.height / 2 - bounds.top,
    ];
  });

  context.beginPath();
  context.moveTo(...points[0]);

  for (let index = 1; index < points.length; index++) {
    const [x0, y0] = points[index - 1];
    const [x1, y1] = points[index];
    if (vertical) {
      const middle = (y0 + y1) / 2;
      context.bezierCurveTo(x0, middle, x1, middle, x1, y1);
    } else {
      const middle = (x0 + x1) / 2;
      context.bezierCurveTo(middle, y0, middle, y1, x1, y1);
    }
  }

  context.stroke();
}

if ("ResizeObserver" in window) {
  new ResizeObserver(drawRoute).observe(route);
}
window.addEventListener("resize", drawRoute);
drawRoute();

const portrait = document.querySelector("#portrait-photo");
const portraitPrint = document.querySelector(".portrait-print");
const shuffle = document.querySelector(".portrait-shuffle");
const portraitStatus = document.querySelector("#portrait-status");
const morePortraits = document.querySelector("#more-portraits");
const portraits = [portrait, ...morePortraits.content.querySelectorAll("img")].map((photo) => ({
  src: photo.getAttribute("src"),
  alt: photo.alt,
}));
let remainingPortraits = [...portraits];
let currentPortrait;
let portraitTilt = -5;
const reducePortraitMotion = matchMedia("(prefers-reduced-motion: reduce)");

async function swapPortrait(photo, preview, animate) {
  const nextTilt = (portraitTilt < 0 ? 1 : -1) * (3 + Math.random() * 4);
  let outgoing;

  if (animate) {
    outgoing = portraitPrint.animate([
      { transform: `rotate(${portraitTilt}deg)`, opacity: 1 },
      { transform: `translate(-36px, -14px) rotate(${portraitTilt - 16}deg) scale(.92)`, opacity: 0 },
    ], { duration: 170, easing: "ease-in", fill: "forwards" });
    await outgoing.finished;
  }

  portrait.src = preview.src;
  portrait.alt = photo.alt;
  portrait.width = preview.naturalWidth;
  portrait.height = preview.naturalHeight;
  portraitTilt = nextTilt;
  portraitPrint.style.setProperty("--portrait-tilt", `${portraitTilt}deg`);

  if (outgoing) {
    outgoing.cancel();
    const incoming = portraitPrint.animate([
      { transform: `translate(30px, 16px) rotate(${portraitTilt + 12}deg) scale(.93)`, opacity: 0 },
      { transform: `rotate(${portraitTilt}deg)`, opacity: 1 },
    ], { duration: 300, easing: "cubic-bezier(.18, .8, .3, 1)" });
    await incoming.finished;
  }
}

async function showAnotherPortrait(announce) {
  if (shuffle.getAttribute("aria-disabled") === "true") return;
  shuffle.setAttribute("aria-disabled", "true");

  try {
    if (!remainingPortraits.length) {
      remainingPortraits = [...portraits];
    }

    const choices = remainingPortraits.filter((photo) => photo !== currentPortrait);
    while (choices.length) {
      const index = Math.floor(Math.random() * choices.length);
      const [photo] = choices.splice(index, 1);
      remainingPortraits.splice(remainingPortraits.indexOf(photo), 1);
      const preview = new Image();
      preview.src = photo.src;

      try {
        await preview.decode();
      } catch {
        portraits.splice(portraits.indexOf(photo), 1);
        continue;
      }

      const animate = announce && !reducePortraitMotion.matches && "animate" in portraitPrint;
      await swapPortrait(photo, preview, animate);
      currentPortrait = photo;
      if (announce) portraitStatus.textContent = photo.alt;
      break;
    }
  } finally {
    shuffle.hidden = portraits.length < 2;
    shuffle.removeAttribute("aria-disabled");
  }
}

if (portraits.length > 1) {
  shuffle.addEventListener("click", () => showAnotherPortrait(true));
  showAnotherPortrait(false);
}
