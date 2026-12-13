const album = [...document.querySelector("#dance-photos").content.querySelectorAll("img")];
const collage = document.querySelector(".dance-collage");
const table = document.querySelector(".collage-table");
const shuffleButton = document.querySelector("#shuffle-dance");
const collageStatus = document.querySelector("#collage-status");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const scatterSize = 24;
let currentPhotos = [];

function shuffled(items) {
  const result = [...items];
  for (let index = result.length - 1; index > 0; index--) {
    const swap = Math.floor(Math.random() * (index + 1));
    [result[index], result[swap]] = [result[swap], result[index]];
  }
  return result;
}

function nextPhotos() {
  const newPhotos = album.filter((photo) => !currentPhotos.includes(photo));
  return shuffled([...shuffled(newPhotos), ...shuffled(currentPhotos)].slice(0, scatterSize));
}

function jitter(amount) {
  return (Math.random() - 0.5) * amount;
}

function placeCard(card, index, count) {
  const row = Math.floor(index / 6);
  const phoneRow = Math.floor(index / 4);
  const angle = jitter(42);

  card.style.setProperty("--x", `${11 + (index % 6) * 15.6 + jitter(7)}%`);
  card.style.setProperty("--y", `${17 + row * (66 / Math.max(1, Math.ceil(count / 6) - 1)) + jitter(7)}%`);
  card.style.setProperty("--width", `${15 + jitter(7)}%`);
  card.style.setProperty("--phone-x", `${14 + (index % 4) * 24 + jitter(9)}%`);
  card.style.setProperty("--phone-y", `${11 + phoneRow * (78 / Math.max(1, Math.ceil(count / 4) - 1)) + jitter(5)}%`);
  card.style.setProperty("--phone-width", `${28 + jitter(9)}%`);
  card.style.setProperty("--angle", `${angle}deg`);
  card.style.setProperty("--stack-order", Math.floor(Math.random() * count));
}

async function prepareCards(selection) {
  const cards = await Promise.all(selection.map(async (source) => {
    const image = new Image();
    image.src = source.getAttribute("src");
    image.alt = "";
    try {
      await image.decode();
    } catch {
      return null;
    }

    const frame = document.createElement("div");
    frame.className = "collage-photo";
    const print = document.createElement("div");
    print.className = "collage-print";
    const aspect = image.naturalWidth > image.naturalHeight ? 1.13 : 0.88;
    frame.style.setProperty("--aspect", aspect);
    print.append(image);
    frame.append(print);
    return frame;
  }));

  return cards.filter(Boolean);
}

async function animateCards(cards, gathering) {
  const animations = cards.map((card, index) => {
    const x = table.clientWidth / 2 - card.offsetLeft;
    const y = table.clientHeight / 2 - card.offsetTop;
    const settled = { transform: "translate(-50%, -50%) rotate(var(--angle))", opacity: 1 };
    const stacked = {
      transform: `translate(calc(-50% + ${x}px), calc(-50% + ${y}px)) rotate(${index % 5 * 4 - 8}deg) scale(.27)`,
      opacity: 0.86,
    };
    return card.animate(gathering ? [settled, stacked] : [stacked, settled], {
      duration: gathering ? 330 : 460,
      delay: (index % 8) * 11,
      easing: gathering ? "cubic-bezier(.5, 0, .85, .4)" : "cubic-bezier(.12, .74, .28, 1)",
      fill: gathering ? "forwards" : "backwards",
    });
  });
  await Promise.all(animations.map((animation) => animation.finished));
}

async function scatter(initial = false) {
  if (shuffleButton.getAttribute("aria-disabled") === "true") return;
  shuffleButton.setAttribute("aria-disabled", "true");
  table.classList.add("collage-shuffling");

  try {
    const selection = nextPhotos();
    const cards = await prepareCards(selection);
    if (!cards.length) return;

    cards.forEach((card, index) => placeCard(card, index, cards.length));
    const animated = !initial && !reducedMotion.matches && "animate" in Element.prototype;
    if (animated) await animateCards([...table.children], true);

    table.replaceChildren(...cards);
    collage.hidden = false;
    shuffleButton.hidden = album.length < 2;
    currentPhotos = selection;
    if (animated) await animateCards(cards, false);
    if (!initial) collageStatus.textContent = `Shuffled ${cards.length} dance photos.`;
  } finally {
    table.classList.remove("collage-shuffling");
    shuffleButton.removeAttribute("aria-disabled");
  }
}

if (album.length) {
  shuffleButton.addEventListener("click", () => scatter());
  scatter(true);
}
