const D = [1, 2, 3, 4, 5, 6, 7, 8, 7, 6, 5, 4, 3, 2];

function renderClock(targetId) {
  const root = document.getElementById(targetId);
  if (!root) return;
  root.innerHTML = D.map((d, n) => {
    const cls = d === 8 ? "apex" : d === 4 ? "four" : "";
    return `<div class="${cls}" title="n=${n}">${d}</div>`;
  }).join("");
}

document.addEventListener("DOMContentLoaded", () => {
  renderClock("clock-strip");
  const year = document.getElementById("year");
  if (year) year.textContent = String(new Date().getFullYear());
});
