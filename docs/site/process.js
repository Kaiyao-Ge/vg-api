// Switch between the versions of an example, and mark the source line of a step.
for (const box of document.querySelectorAll(".process")) {
  const buttons = box.querySelectorAll(".switch button"), versions = box.querySelectorAll(".version");
  buttons.forEach((button, k) => button.addEventListener("click", () => {
    versions.forEach((version, i) => version.hidden = i !== k);
    buttons.forEach((other, i) => other.setAttribute("aria-pressed", i === k));
  }));
  for (const version of versions) {
    for (const step of version.querySelectorAll("li[data-line]")) {
      const row = version.querySelector(`.row[data-line="${step.dataset.line}"]`);
      if (!row) continue;
      row.tabIndex = 0;
      for (const item of [step, row]) {
        const mark = () => {
          const on = [step, row].some(element => element.matches(":focus, :hover"));
          row.classList.toggle("marked", on);
          step.classList.toggle("marked", on);
        };
        for (const event of ["mouseenter", "mouseleave", "focus", "blur"]) item.addEventListener(event, mark);
      }
    }
  }
}
