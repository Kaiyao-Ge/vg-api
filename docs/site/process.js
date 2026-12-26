// Switch between the versions of an example, and mark the source line of a step.
for (const box of document.querySelectorAll(".process")) {
  const buttons = box.querySelectorAll(".switch button"), versions = box.querySelectorAll(".version");
  buttons.forEach((button, k) => button.addEventListener("click", () => {
    versions.forEach((version, i) => version.hidden = i !== k);
    buttons.forEach((other, i) => other.setAttribute("aria-pressed", i === k));
  }));
  for (const step of box.querySelectorAll("li[data-line]")) {
    const rows = step.closest(".version").querySelectorAll(`.row[data-line="${step.dataset.line}"]`);
    const mark = on => rows.forEach(row => row.classList.toggle("marked", on));
    for (const event of ["mouseenter", "focus"]) step.addEventListener(event, () => mark(true));
    for (const event of ["mouseleave", "blur"]) step.addEventListener(event, () => mark(false));
  }
}
